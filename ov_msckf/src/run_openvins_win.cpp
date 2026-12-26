/*
 * Native Windows & Linux (RK3566) ROS-Free OpenVINS Runner, Recorder & Offline Replayer
 * Modes:
 *   1. --mode sim     [--mono] [--max_frames N] [--headless]
 *   2. --mode euroc   --path <mav0_dir> [--mono] [--max_frames N] [--headless]
 *   3. --mode live    [--cam 1] [--imu COM5] [--baud 115200] [--record] [--record_dir <dir>] [--duration <sec>]
 *   4. --mode record  [--cam 1] [--imu COM5] [--baud 115200] [--record_dir <dir>] [--duration <sec>]
 *   5. --mode replay  [--path <recorded_dir>] [--realtime | --fast] [--speed <factor>]
 */

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#endif

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/videoio/registry.hpp>
#include <opencv2/imgcodecs.hpp>

#include <Eigen/Dense>

#include "core/VioManager.h"
#include "sim/Simulator.h"
#include "utils/dataset_reader.h"
#include "utils/quat_ops.h"
#include "utils/OpenVinsBlackbox.h"
#include "utils/LiveDatasetRecorder.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace ov_msckf;
using namespace ov_core;

namespace {

// ============================================================================
// 1. Cross-Platform 200Hz WitMotion 0x55 Raw IMU Reader (Windows COM* & Linux)
//    Preserves 100% physical raw specific force & angular velocity for OpenVINS
// ============================================================================
struct RawImuSample {
    double timestamp = 0.0;
    Eigen::Vector3d wm = Eigen::Vector3d::Zero();
    Eigen::Vector3d am = Eigen::Vector3d(0.0, 0.0, 9.81);
};

class WitMotionImuDriver {
public:
    WitMotionImuDriver(std::string port, int baud)
        : port_(std::move(port)), baud_(baud) {}

    ~WitMotionImuDriver() { stop(); }

    bool start() {
        if (running_.load()) return connected_.load();
        t0_ = std::chrono::steady_clock::now();

#ifdef _WIN32
        auto open_serial_win = [](const std::string& c, int baud, DWORD* out_err = nullptr) -> HANDLE {
            std::string dev = "\\\\.\\" + c;
            HANDLE h = CreateFileA(dev.c_str(), GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
            if (h == INVALID_HANDLE_VALUE) {
                if (out_err) *out_err = GetLastError();
                return INVALID_HANDLE_VALUE;
            }
            DCB dcb{};
            dcb.DCBlength = sizeof(dcb);
            if (GetCommState(h, &dcb)) {
                dcb.BaudRate = baud;
                dcb.ByteSize = 8;
                dcb.StopBits = ONESTOPBIT;
                dcb.Parity = NOPARITY;
                dcb.fBinary = TRUE;
                dcb.fDtrControl = DTR_CONTROL_ENABLE;
                dcb.fRtsControl = RTS_CONTROL_ENABLE;
                SetCommState(h, &dcb);
            }
            COMMTIMEOUTS to = {MAXDWORD, MAXDWORD, 4, 0, 10};
            SetCommTimeouts(h, &to);
            SetupComm(h, 4096, 1024);
            PurgeComm(h, PURGE_RXCLEAR | PURGE_TXCLEAR);
            return h;
        };

        auto has_valid_witmotion = [](HANDLE h, int wait_ms, size_t* out_bytes = nullptr) -> bool {
            std::vector<uint8_t> buf;
            buf.reserve(512);
            uint8_t chunk[128];
            int valid_cnt = 0;
            auto ts0 = std::chrono::steady_clock::now();
            while (std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - ts0).count() < wait_ms) {
                DWORD nr = 0;
                if (ReadFile(h, chunk, sizeof(chunk), &nr, NULL) && nr > 0) {
                    buf.insert(buf.end(), chunk, chunk + nr);
                    if (out_bytes) *out_bytes = buf.size();
                    size_t i = 0;
                    while (i + 11 <= buf.size()) {
                        if (buf[i] != 0x55) { i++; continue; }
                        uint8_t sum = 0;
                        for (int k = 0; k < 10; ++k) sum += buf[i + k];
                        uint8_t pt = buf[i + 1];
                        if (sum == buf[i + 10] && pt >= 0x50 && pt <= 0x5F) {
                            valid_cnt++;
                            if (valid_cnt >= 2) return true;
                            i += 11;
                        } else {
                            i++;
                        }
                    }
                } else {
                    Sleep(5);
                }
            }
            if (out_bytes) *out_bytes = buf.size();
            return false;
        };

        const uint8_t unlock_cmd[5]   = {0xFF, 0xAA, 0x69, 0x88, 0xB5};
        const uint8_t rate200_cmd[5]  = {0xFF, 0xAA, 0x03, 0x0B, 0x00};
        const uint8_t baud115k_cmd[5] = {0xFF, 0xAA, 0x04, 0x06, 0x00};
        const uint8_t save_cmd[5]     = {0xFF, 0xAA, 0x00, 0x00, 0x00};

        DWORD is_appcontainer = 0, tok_ret = 0;
        HANDLE h_tok = NULL;
        if (OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &h_tok)) {
            GetTokenInformation(h_tok, TokenIsAppContainer, &is_appcontainer, sizeof(is_appcontainer), &tok_ret);
            CloseHandle(h_tok);
        }
        if (is_appcontainer) {
            std::printf("[OpenVINS-Win] Process is running inside Windows AppContainer sandbox (TokenIsAppContainer=1).\n");
            std::fflush(stdout);
        }

        std::vector<std::string> os_ports;
        DWORD dos_len = 0, qdd_err = 0;
        for (size_t bsz : {size_t(131072), size_t(524288), size_t(2097152)}) {
            std::vector<char> dos_buf(bsz, '\0');
            dos_len = QueryDosDeviceA(NULL, dos_buf.data(), static_cast<DWORD>(dos_buf.size()));
            if (dos_len > 0) {
                const char* p = dos_buf.data();
                while (*p != '\0') {
                    std::string name(p);
                    if (name.size() >= 4 && name.rfind("COM", 0) == 0 && std::isdigit(static_cast<unsigned char>(name[3]))) {
                        os_ports.push_back(name);
                    }
                    p += name.size() + 1;
                }
                break;
            }
            qdd_err = GetLastError();
            if (qdd_err != ERROR_INSUFFICIENT_BUFFER) break;
        }

        std::vector<std::string> cands;
        auto add_cand = [&](const std::string& c) {
            if (c.empty() || c[0] == '/') return;
            for (const auto& s : cands) if (s == c) return;
            cands.push_back(c);
        };
        if (!os_ports.empty()) {
            std::printf("[OpenVINS-Win] Active OS serial ports detected:");
            for (const auto& op : os_ports) std::printf(" %s", op.c_str());
            std::printf("\n");
            std::fflush(stdout);
            for (const auto& op : os_ports) {
                if (op == port_) add_cand(op);
            }
            for (const auto& op : os_ports) add_cand(op);
        } else {
            std::printf("[OpenVINS-Win] QueryDosDeviceA returned 0 (Win32 err=%lu); probing COM1..COM64...\n", static_cast<unsigned long>(qdd_err));
            std::fflush(stdout);
            add_cand(port_);
            for (int k = 1; k <= 64; ++k) add_cand("COM" + std::to_string(k));
        }

        std::vector<int> baud_cands = {baud_, 115200, 9600, 230400, 460800, 921600, 57600, 38400};
        std::vector<int> unique_bauds;
        for (int b : baud_cands) {
            bool seen = false;
            for (int u : unique_bauds) if (u == b) { seen = true; break; }
            if (!seen && b > 0) unique_bauds.push_back(b);
        }

        HANDLE h_good = INVALID_HANDLE_VALUE;
        for (const auto& c : cands) {
            for (int test_baud : unique_bauds) {
                DWORD err = 0;
                HANDLE h = open_serial_win(c, test_baud, &err);
                if (h == INVALID_HANDLE_VALUE) {
                    if (err == ERROR_ACCESS_DENIED) {
                        std::printf("[OpenVINS-Win] Serial port %s is BUSY / ACCESS_DENIED (occupied by another process).\n", c.c_str());
                        std::fflush(stdout);
                    }
                    break; // No need to test other bauds if port cannot be opened
                }
                size_t rx_bytes = 0;
                int wait_ms = (test_baud == 9600) ? 360 : 260;
                if (has_valid_witmotion(h, wait_ms, &rx_bytes)) {
                    if (test_baud == 9600) {
                        std::printf("[OpenVINS-Win] Detected WitMotion IMU on %s @ 9600 baud; upgrading to 115200 baud @ 200Hz...\n",
                                    c.c_str());
                        DWORD nw = 0;
                        WriteFile(h, unlock_cmd, 5, &nw, NULL);
                        Sleep(25);
                        WriteFile(h, rate200_cmd, 5, &nw, NULL);
                        Sleep(25);
                        WriteFile(h, baud115k_cmd, 5, &nw, NULL);
                        Sleep(50);
                        CloseHandle(h);

                        HANDLE h115 = open_serial_win(c, 115200);
                        if (h115 != INVALID_HANDLE_VALUE) {
                            WriteFile(h115, unlock_cmd, 5, &nw, NULL);
                            Sleep(20);
                            WriteFile(h115, rate200_cmd, 5, &nw, NULL);
                            Sleep(20);
                            WriteFile(h115, save_cmd, 5, &nw, NULL);
                            Sleep(30);
                            PurgeComm(h115, PURGE_RXCLEAR);
                            if (has_valid_witmotion(h115, 300)) {
                                h_good = h115;
                                port_ = c;
                                baud_ = 115200;
                                break;
                            }
                            CloseHandle(h115);
                        }
                        HANDLE h_fb = open_serial_win(c, 9600);
                        if (h_fb != INVALID_HANDLE_VALUE && has_valid_witmotion(h_fb, 300)) {
                            h_good = h_fb;
                            port_ = c;
                            baud_ = 9600;
                            break;
                        }
                        if (h_fb != INVALID_HANDLE_VALUE) CloseHandle(h_fb);
                    } else {
                        DWORD nw = 0;
                        WriteFile(h, unlock_cmd, 5, &nw, NULL);
                        Sleep(15);
                        WriteFile(h, rate200_cmd, 5, &nw, NULL);
                        PurgeComm(h, PURGE_RXCLEAR);
                        h_good = h;
                        port_ = c;
                        baud_ = test_baud;
                        break;
                    }
                } else {
                    if (rx_bytes > 0) {
                        std::printf("[OpenVINS-Win] Port %s @ %d baud received %zu bytes, but no WitMotion 0x55 frame.\n",
                                    c.c_str(), test_baud, rx_bytes);
                        std::fflush(stdout);
                    }
                    CloseHandle(h);
                }
            }
            if (h_good != INVALID_HANDLE_VALUE) break;
        }
        if (h_good == INVALID_HANDLE_VALUE) {
            connected_.store(false);
            return false;
        }
        win_handle_ = reinterpret_cast<void*>(h_good);
        connected_.store(true);
#else
        std::vector<std::string> cands = {port_, "/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyACM0", "/dev/ttyS3"};
        int fd_good = -1;
        for (const auto& c : cands) {
            if (c.empty() || c[0] != '/') continue;
            int fd = ::open(c.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
            if (fd < 0) continue;
            struct termios tty{};
            if (tcgetattr(fd, &tty) == 0) {
                speed_t spd = (baud_ == 115200) ? B115200 : B9600;
                cfsetospeed(&tty, spd);
                cfsetispeed(&tty, spd);
                tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8 | CLOCAL | CREAD;
                tty.c_cflag &= ~(PARENB | PARODD | CSTOPB);
                tty.c_iflag &= ~(IGNBRK | IXON | IXOFF | IXANY);
                tty.c_lflag = 0;
                tty.c_oflag = 0;
                tty.c_cc[VMIN] = 0;
                tty.c_cc[VTIME] = 1;
                tcsetattr(fd, TCSANOW, &tty);
            }
            uint8_t probe[128];
            bool ok = false;
            for (int t = 0; t < 8 && !ok; ++t) {
                usleep(15000);
                ssize_t nr = ::read(fd, probe, sizeof(probe));
                if (nr > 0) {
                    for (ssize_t k = 0; k < nr; ++k) {
                        if (probe[k] == 0x55) { ok = true; break; }
                    }
                }
            }
            if (ok) {
                fd_good = fd;
                port_ = c;
                break;
            }
            ::close(fd);
        }
        if (fd_good < 0) {
            connected_.store(false);
            return false;
        }
        const uint8_t unlock_cmd[5]  = {0xFF, 0xAA, 0x69, 0x88, 0xB5};
        const uint8_t rate200_cmd[5] = {0xFF, 0xAA, 0x03, 0x0B, 0x00};
        (void)::write(fd_good, unlock_cmd, 5);
        usleep(10000);
        (void)::write(fd_good, rate200_cmd, 5);
        fd_ = fd_good;
        connected_.store(true);
#endif
        running_.store(true);
        worker_ = std::thread(&WitMotionImuDriver::loop, this);
        return true;
    }

    void stop() {
        running_.store(false);
        if (worker_.joinable()) worker_.join();
#ifdef _WIN32
        if (win_handle_ != nullptr) {
            CloseHandle(reinterpret_cast<HANDLE>(win_handle_));
            win_handle_ = nullptr;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        connected_.store(false);
    }

    double now_rel_sec() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    }

    std::vector<RawImuSample> pop_all() {
        std::lock_guard<std::mutex> lk(mtx_);
        std::vector<RawImuSample> out(queue_.begin(), queue_.end());
        queue_.clear();
        return out;
    }

    size_t discard_older_than(double min_ts) {
        std::lock_guard<std::mutex> lk(mtx_);
        size_t removed = 0;
        while (!queue_.empty() && queue_.front().timestamp < min_ts) {
            queue_.pop_front();
            removed++;
        }
        return removed;
    }

    bool wait_until_ts(double target_ts, int max_wait_ms) {
        std::unique_lock<std::mutex> lk(mtx_);
        return cv_.wait_for(lk, std::chrono::milliseconds(max_wait_ms), [&]() {
            return !running_.load() || latest_ts_ >= target_ts;
        });
    }

    double imu_rate_hz() const { return imu_rate_hz_.load(); }
    std::string port() const { return port_; }
    int baud() const { return baud_; }

private:
    void loop() {
        std::vector<uint8_t> buf;
        buf.reserve(1024);
        uint8_t chunk[256];
        bool has_acc = false;
        Eigen::Vector3d last_acc(0.0, 0.0, 9.81);
        double last_ts = -1.0;
        auto rate_t0 = std::chrono::steady_clock::now();
        int rate_cnt = 0;

        while (running_.load()) {
            int n_got = 0;
#ifdef _WIN32
            DWORD nr = 0;
            if (win_handle_ && ReadFile(reinterpret_cast<HANDLE>(win_handle_), chunk, sizeof(chunk), &nr, NULL) && nr > 0) {
                n_got = static_cast<int>(nr);
            }
#else
            if (fd_ >= 0) {
                ssize_t nr = ::read(fd_, chunk, sizeof(chunk));
                if (nr > 0) n_got = static_cast<int>(nr);
            }
#endif
            if (n_got <= 0) {
#ifndef _WIN32
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
                continue;
            }
            const double t_arr = now_rel_sec();
            buf.insert(buf.end(), chunk, chunk + n_got);

            struct PendingPair {
                Eigen::Vector3d wm;
                Eigen::Vector3d am;
            };
            std::vector<PendingPair> batch;

            while (buf.size() >= 11) {
                if (buf[0] != 0x55) {
                    buf.erase(buf.begin());
                    continue;
                }
                uint8_t sum = 0;
                for (int i = 0; i < 10; ++i) sum += buf[i];
                if (sum != buf[10]) {
                    buf.erase(buf.begin());
                    continue;
                }
                uint8_t pkt[11];
                std::memcpy(pkt, buf.data(), 11);
                buf.erase(buf.begin(), buf.begin() + 11);

                const uint8_t ptype = pkt[1];
                const int16_t v0 = static_cast<int16_t>(static_cast<uint16_t>(pkt[2]) | (static_cast<uint16_t>(pkt[3]) << 8));
                const int16_t v1 = static_cast<int16_t>(static_cast<uint16_t>(pkt[4]) | (static_cast<uint16_t>(pkt[5]) << 8));
                const int16_t v2 = static_cast<int16_t>(static_cast<uint16_t>(pkt[6]) | (static_cast<uint16_t>(pkt[7]) << 8));

                if (ptype == 0x51) {
                    last_acc.x() = (v0 / 32768.0) * 16.0 * 9.80665;
                    last_acc.y() = (v1 / 32768.0) * 16.0 * 9.80665;
                    last_acc.z() = (v2 / 32768.0) * 16.0 * 9.80665;
                    has_acc = true;
                } else if (ptype == 0x52 && has_acc) {
                    const double deg2rad = M_PI / 180.0;
                    Eigen::Vector3d wm(
                        (v0 / 32768.0) * 2000.0 * deg2rad,
                        (v1 / 32768.0) * 2000.0 * deg2rad,
                        (v2 / 32768.0) * 2000.0 * deg2rad
                    );
                    batch.push_back(PendingPair{wm, last_acc});
                }
            }

            if (!batch.empty()) {
                const int K = static_cast<int>(batch.size());
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    for (int k = 0; k < K; ++k) {
                        // Reconstruct uniform 200Hz (5ms) sample timestamps if USB-UART bulk transfer batched packets
                        double ts = t_arr - (K - 1 - k) * 0.005;
                        if (last_ts >= 0.0 && ts <= last_ts + 0.0005) {
                            ts = last_ts + 0.001;
                        }
                        last_ts = ts;
                        latest_ts_ = ts;
                        queue_.push_back(RawImuSample{ts, batch[k].wm, batch[k].am});
                        if (queue_.size() > 4000) queue_.pop_front();
                    }
                }
                cv_.notify_all();

                rate_cnt += K;
                auto now = std::chrono::steady_clock::now();
                double dt_r = std::chrono::duration<double>(now - rate_t0).count();
                if (dt_r >= 0.5) {
                    double inst_hz = rate_cnt / dt_r;
                    double prev = imu_rate_hz_.load();
                    imu_rate_hz_.store(prev > 1.0 ? (0.7 * prev + 0.3 * inst_hz) : inst_hz);
                    rate_cnt = 0;
                    rate_t0 = now;
                }
            }
        }
        cv_.notify_all();
    }

    std::string port_;
    int baud_ = 115200;
    std::chrono::steady_clock::time_point t0_;
    std::atomic<bool> connected_{false};
    std::atomic<bool> running_{false};
    std::atomic<double> imu_rate_hz_{0.0};
    std::thread worker_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<RawImuSample> queue_;
    double latest_ts_ = -1.0;
    void* win_handle_ = nullptr;
    int fd_ = -1;
};

// ============================================================================
// 1b. Dedicated Asynchronous USB Stereo/Mono Camera Capture Driver
//     Decouples UVC hardware grab() & MJPG decode from VIO/GUI thread so
//     the camera never drops VSYNC frames and stamps exact arrival timestamps.
// ============================================================================
struct CameraFramePacket {
    uint64_t seq = 0;
    double timestamp = 0.0;
    cv::Mat img0;
    cv::Mat img1;
};

class AsyncCameraDriver {
public:
    AsyncCameraDriver(cv::VideoCapture&& cap, bool is_stereo, int eye_w, int eye_h, std::function<double()> clock_fn)
        : cap_(std::move(cap)), is_stereo_(is_stereo), eye_w_(eye_w), eye_h_(eye_h), clock_fn_(std::move(clock_fn)) {}

    ~AsyncCameraDriver() { stop(); }

    void start() {
        if (running_.load()) return;
        running_.store(true);
        worker_ = std::thread(&AsyncCameraDriver::loop, this);
    }

    void stop() {
        running_.store(false);
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        if (cap_.isOpened()) cap_.release();
    }

    bool pop_next(CameraFramePacket& out, int timeout_ms = 500) {
        std::unique_lock<std::mutex> lk(mtx_);
        bool ok = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
            return !running_.load() || !queue_.empty();
        });
        if (!ok || queue_.empty()) return false;
        out = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    double capture_fps() const { return cap_fps_.load(); }
    uint64_t dropped_frames() const { return dropped_.load(); }

private:
    void loop() {
        uint64_t seq = 0;
        auto fps_t0 = std::chrono::steady_clock::now();
        int fps_cnt = 0;
        cv::Mat raw, gray;

        while (running_.load()) {
            if (!cap_.grab()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            // Stamp hardware frame arrival immediately upon UVC grab() completion
            const double t_cam = clock_fn_();
            if (!cap_.retrieve(raw) || raw.empty()) continue;

            if (raw.channels() == 3) cv::cvtColor(raw, gray, cv::COLOR_BGR2GRAY);
            else if (raw.channels() == 4) cv::cvtColor(raw, gray, cv::COLOR_BGRA2GRAY);
            else gray = raw;

            CameraFramePacket pkt;
            pkt.seq = ++seq;
            pkt.timestamp = t_cam;

            if (is_stereo_ && gray.cols >= 2 * gray.rows) {
                const int half_w = gray.cols / 2;
                cv::Mat half0 = gray.colRange(0, half_w);
                cv::Mat half1 = gray.colRange(half_w, half_w * 2);
                if (half0.cols != eye_w_ || half0.rows != eye_h_) {
                    cv::resize(half0, pkt.img0, cv::Size(eye_w_, eye_h_));
                    cv::resize(half1, pkt.img1, cv::Size(eye_w_, eye_h_));
                } else {
                    pkt.img0 = half0.clone();
                    pkt.img1 = half1.clone();
                }
            } else {
                if (gray.cols != eye_w_ || gray.rows != eye_h_) {
                    cv::resize(gray, pkt.img0, cv::Size(eye_w_, eye_h_));
                } else {
                    pkt.img0 = gray.clone();
                }
            }

            {
                std::lock_guard<std::mutex> lk(mtx_);
                while (queue_.size() >= 4) {
                    queue_.pop_front();
                    dropped_.fetch_add(1);
                }
                queue_.push_back(std::move(pkt));
            }
            cv_.notify_all();

            fps_cnt++;
            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - fps_t0).count();
            if (dt >= 0.5) {
                double inst = fps_cnt / dt;
                double prev = cap_fps_.load();
                cap_fps_.store(prev > 1.0 ? (0.7 * prev + 0.3 * inst) : inst);
                fps_cnt = 0;
                fps_t0 = now;
            }
        }
        cv_.notify_all();
    }

    cv::VideoCapture cap_;
    bool is_stereo_ = true;
    int eye_w_ = 640;
    int eye_h_ = 480;
    std::function<double()> clock_fn_;
    std::atomic<bool> running_{false};
    std::atomic<double> cap_fps_{0.0};
    std::atomic<uint64_t> dropped_{0};
    std::thread worker_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<CameraFramePacket> queue_;
};

// ============================================================================
// 2. Parameter Presets (EuRoC MAV & Custom Calibrated 640x480 Live Hardware)
// ============================================================================
VioManagerOptions make_euroc_params(bool use_stereo, bool real_sensor_inflation = true, bool calib_online = false) {
    VioManagerOptions params;

    Eigen::Matrix<double, 8, 1> intr0;
    intr0 << 458.654, 457.296, 367.215, 248.375, -0.28340811, 0.07395907, 0.00019359, 1.76187114e-05;
    Eigen::Matrix4d T_CtoI_0;
    T_CtoI_0 <<  0.0148655429818, -0.999880929698,   0.00414029679422, -0.0216401454975,
                 0.999557249008,   0.0149672133247,  0.025715529948,   -0.064676986768,
                -0.0257744366974,  0.00375618835797, 0.999660727178,    0.00981073058949,
                 0.0,              0.0,              0.0,               1.0;
    Eigen::Matrix<double, 7, 1> extr0;
    extr0.block(0, 0, 4, 1) = rot_2_quat(T_CtoI_0.block(0, 0, 3, 3).transpose());
    extr0.block(4, 0, 3, 1) = -T_CtoI_0.block(0, 0, 3, 3).transpose() * T_CtoI_0.block(0, 3, 3, 1);

    params.camera_fisheye[0] = false;
    params.camera_intrinsics[0] = intr0;
    params.camera_extrinsics[0] = extr0;
    params.camera_wh[0] = {752, 480};

    if (use_stereo) {
        Eigen::Matrix<double, 8, 1> intr1;
        intr1 << 457.587, 456.134, 379.999, 255.238, -0.28368365, 0.07451284, -0.00010473, -3.55590700e-05;
        Eigen::Matrix4d T_CtoI_1;
        T_CtoI_1 <<  0.0125552670891, -0.999755099723,  0.0182237714554, -0.0198435579556,
                     0.999598781151,   0.0130119051815, 0.0251588363115,  0.0453689425024,
                    -0.0253898008918,  0.0179005838253, 0.999517347078,   0.00786212447038,
                     0.0,              0.0,             0.0,              1.0;
        Eigen::Matrix<double, 7, 1> extr1;
        extr1.block(0, 0, 4, 1) = rot_2_quat(T_CtoI_1.block(0, 0, 3, 3).transpose());
        extr1.block(4, 0, 3, 1) = -T_CtoI_1.block(0, 0, 3, 3).transpose() * T_CtoI_1.block(0, 3, 3, 1);

        params.camera_fisheye[1] = false;
        params.camera_intrinsics[1] = intr1;
        params.camera_extrinsics[1] = extr1;
        params.camera_wh[1] = {752, 480};
    }

    params.state_options.num_cameras = use_stereo ? 2 : 1;
    params.use_stereo = use_stereo;
    params.use_aruco = false;
    params.init_window_time = 0.75;
    params.init_imu_thresh = 1.2;

    // P1: Faster SLAM landmark anchoring for fixed-baseline stereo (0.8s vs 2.0s)
    params.dt_slam_delay = use_stereo ? 0.8 : 1.5;

    // P4: Denser uniform spatial grid (7x5) + bounded per-frame MSCKF update batch size
    params.fast_threshold = 12;
    params.grid_x = 7;
    params.grid_y = 5;
    params.num_pts = 150;

    // P2: Dynamic flight vibration & motion-blur noise inflation for real drone data
    if (real_sensor_inflation) {
        params.imu_noises.sigma_w   = 1.6968e-04 * 2.0;
        params.imu_noises.sigma_w_2 = params.imu_noises.sigma_w * params.imu_noises.sigma_w;
        params.imu_noises.sigma_a   = 2.0000e-03 * 2.0;
        params.imu_noises.sigma_a_2 = params.imu_noises.sigma_a * params.imu_noises.sigma_a;

        params.msckf_options.sigma_pix = 1.35;
        params.msckf_options.sigma_pix_sq = 1.35 * 1.35;
        params.msckf_options.chi2_multipler = 6;
        params.slam_options.sigma_pix = 1.35;
        params.slam_options.sigma_pix_sq = 1.35 * 1.35;
        params.slam_options.chi2_multipler = 6;
    }

    params.state_options.imu_avg = true;
    params.state_options.do_fej = true;
    params.state_options.use_rk4_integration = true;
    // P1: Lock factory Kalibr extrinsics & FPGA-synced timeoffset unless --calib_online is requested
    params.state_options.do_calib_camera_pose = calib_online;
    params.state_options.do_calib_camera_intrinsics = false;
    params.state_options.do_calib_camera_timeoffset = calib_online;
    params.state_options.max_slam_features = 50;
    params.state_options.max_slam_in_update = 25;
    params.state_options.max_msckf_in_update = 40;
    params.state_options.feat_rep_slam = LandmarkRepresentation::from_string("ANCHORED_FULL_INVERSE_DEPTH");

    // P3: Official global-shutter FPGA-synced EuRoC MAV preset (disable UVC rolling-shutter handheld guards)
    params.rolling_shutter_dt_sec = 0.0;
    params.enable_rot_jump_guard = false;
    params.enable_stereo_anchor_reloc = false;
    params.use_zupt = true;
    params.use_watchdog_reset = true;
    return params;
}

VioManagerOptions make_live_custom_params(bool use_stereo, int width, int height, const std::string& calib_override = "", const std::string& cam_imu_override = "") {
    VioManagerOptions params;

    Eigen::Matrix<double, 8, 1> intr0;
    intr0 << 626.5631, 626.1365, 266.7727, 270.4394, -0.338639, 0.045852, -0.000777, 0.00395;
    Eigen::Matrix<double, 8, 1> intr1 = intr0;

    // Physical mounting from user's rig specification & photos:
    // Camera axes (OpenCV): +X_C = Right, +Y_C = Down, +Z_C = Forward
    // IMU axes:
    //   Camera Forward (+Z_C) = -Z_I  => +Z_I points Backward (camera -> IMU)
    //   Camera Down    (+Y_C) = -Y_I  => +Y_I points Upward
    //   Camera Left    (-X_C) = -X_I  => +X_I points Rightward (+X_C)
    // Lever-arm p_CinI (from IMU center to Camera optical center, in IMU frame):
    //   - IMU is strapped centrally behind the stereo PCB (~2.5 cm behind optical centers => z_I = -0.025 m)
    //   - Camera optical centers are 1 cm higher than IMU center (+Y_I is Up => y_I = +0.010 m)
    //   - Left/Right lenses straddle IMU center symmetrically by +/- B/2 (default B = 0.06 m => x_I = -0.03 / +0.03 m)
    double stereo_baseline_m = 0.060;
    Eigen::Matrix3d R_1to0 = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_1to0(-stereo_baseline_m, 0.0, 0.0);

    std::vector<std::string> calib_cands;
    if (!calib_override.empty()) calib_cands.push_back(calib_override);
    calib_cands.push_back("OpenVINS-zk-dev/config/stereo_calib.yaml");
    calib_cands.push_back("config/stereo_calib.yaml");
    calib_cands.push_back("../../config/stereo_calib.yaml");
    calib_cands.push_back("../config/stereo_calib.yaml");

    for (const auto& cand : calib_cands) {
        std::ifstream chk(cand);
        if (!chk.is_open()) continue;
        chk.close();

        cv::FileStorage fs(cand, cv::FileStorage::READ);
        if (!fs.isOpened()) continue;

        int cw = width, ch = height;
        if (!fs["image_width"].empty()) fs["image_width"] >> cw;
        if (!fs["image_height"].empty()) fs["image_height"] >> ch;

        cv::Mat m_intr0, m_intr1, m_R, m_T;
        fs["cam0_intrinsics"] >> m_intr0;
        fs["cam1_intrinsics"] >> m_intr1;
        fs["R_1to0"] >> m_R;
        fs["T_1to0"] >> m_T;
        fs.release();

        double sx = (cw > 0) ? (static_cast<double>(width) / cw) : 1.0;
        double sy = (ch > 0) ? (static_cast<double>(height) / ch) : 1.0;

        if (m_intr0.total() == 8) {
            cv::Mat r0 = m_intr0.reshape(1, 1);
            for (int k = 0; k < 8; ++k) intr0(k) = r0.at<double>(0, k);
            intr0(0) *= sx; intr0(2) *= sx;
            intr0(1) *= sy; intr0(3) *= sy;
            intr1 = intr0;
        }
        if (m_intr1.total() == 8) {
            cv::Mat r1 = m_intr1.reshape(1, 1);
            for (int k = 0; k < 8; ++k) intr1(k) = r1.at<double>(0, k);
            intr1(0) *= sx; intr1(2) *= sx;
            intr1(1) *= sy; intr1(3) *= sy;
        }
        if (m_R.rows == 3 && m_R.cols == 3) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_1to0(r, c) = m_R.at<double>(r, c);
        }
        if (m_T.total() == 3) {
            cv::Mat rt = m_T.reshape(1, 3);
            t_1to0 = Eigen::Vector3d(rt.at<double>(0, 0), rt.at<double>(1, 0), rt.at<double>(2, 0));
            double b_norm = t_1to0.norm();
            if (b_norm >= 0.015 && b_norm <= 0.250) {
                stereo_baseline_m = b_norm;
            } else if (b_norm > 1e-6) {
                t_1to0 *= (stereo_baseline_m / b_norm);
            }
        }
        std::printf("[OpenVINS-Win] Loaded calibrated stereo intrinsics & baseline (%.2f mm) from %s\n",
                    stereo_baseline_m * 1000.0, cand.c_str());
        break;
    }

    Eigen::Matrix3d R_C0toI;
    R_C0toI << 1.0,  0.0,  0.0,
               0.0, -1.0,  0.0,
               0.0,  0.0, -1.0;
    Eigen::Vector3d p_C0inI(-0.5 * stereo_baseline_m, 0.010, -0.025);
    double calibrated_camimu_dt = 0.0;
    bool has_cam_imu_calib = false;

    std::vector<std::string> cam_imu_cands;
    if (!cam_imu_override.empty()) cam_imu_cands.push_back(cam_imu_override);
    cam_imu_cands.push_back("OpenVINS-zk-dev/config/cam_imu_calib.yaml");
    cam_imu_cands.push_back("config/cam_imu_calib.yaml");
    cam_imu_cands.push_back("../../config/cam_imu_calib.yaml");
    cam_imu_cands.push_back("../config/cam_imu_calib.yaml");
    for (const auto& ecand : cam_imu_cands) {
        std::ifstream echk(ecand);
        if (!echk.is_open()) continue;
        echk.close();

        cv::FileStorage efs(ecand, cv::FileStorage::READ);
        if (!efs.isOpened()) continue;

        cv::Mat m_R_c0i, m_p_c0i, m_bg, m_ba;
        efs["R_C0toI"] >> m_R_c0i;
        efs["p_C0inI"] >> m_p_c0i;
        if (!efs["calib_camimu_dt"].empty()) {
            efs["calib_camimu_dt"] >> calibrated_camimu_dt;
            params.has_offline_camimu_dt = true;
        }
        if (!efs["gyro_bias_rps"].empty()) {
            efs["gyro_bias_rps"] >> m_bg;
        }
        if (!efs["accel_bias_mps2"].empty()) {
            efs["accel_bias_mps2"] >> m_ba;
        }
        efs.release();

        if (m_R_c0i.rows == 3 && m_R_c0i.cols == 3) {
            Eigen::Matrix3d R_raw;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_raw(r, c) = m_R_c0i.at<double>(r, c);
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(R_raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
            if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0) S(2, 2) = -1.0;
            R_C0toI = svd.matrixU() * S * svd.matrixV().transpose();
            has_cam_imu_calib = true;
        }
        if (m_p_c0i.total() == 3) {
            cv::Mat rp = m_p_c0i.reshape(1, 3);
            p_C0inI = Eigen::Vector3d(rp.at<double>(0, 0), rp.at<double>(1, 0), rp.at<double>(2, 0));
            has_cam_imu_calib = true;
        }
        if (m_bg.total() == 3 && m_ba.total() == 3) {
            cv::Mat rbg = m_bg.reshape(1, 3);
            cv::Mat rba = m_ba.reshape(1, 3);
            Eigen::Vector3d bg_c(rbg.at<double>(0, 0), rbg.at<double>(1, 0), rbg.at<double>(2, 0));
            Eigen::Vector3d ba_c(rba.at<double>(0, 0), rba.at<double>(1, 0), rba.at<double>(2, 0));
            if (bg_c.allFinite() && ba_c.allFinite() && bg_c.norm() < 0.25 && ba_c.norm() < 1.0) {
                params.has_calib_imu_biases = true;
                params.init_bg_prior = bg_c;
                params.init_ba_prior = ba_c;
            }
        }
        calibrated_camimu_dt = std::clamp(calibrated_camimu_dt, -0.10, 0.10);
        std::printf("[OpenVINS-Win] Loaded calibrated Camera-IMU extrinsics (p_C0inI=[%+.3f, %+.3f, %+.3f]m, dt=%+.2f ms, bias_prior=%s) from %s\n",
                    p_C0inI.x(), p_C0inI.y(), p_C0inI.z(), calibrated_camimu_dt * 1000.0,
                    params.has_calib_imu_biases ? "YES" : "NO", ecand.c_str());
        break;
    }

    Eigen::Matrix4d T_CtoI_0 = Eigen::Matrix4d::Identity();
    T_CtoI_0.block<3, 3>(0, 0) = R_C0toI;
    T_CtoI_0.block<3, 1>(0, 3) = p_C0inI;

    Eigen::Matrix<double, 7, 1> extr0;
    extr0.block(0, 0, 4, 1) = rot_2_quat(T_CtoI_0.block(0, 0, 3, 3).transpose());
    extr0.block(4, 0, 3, 1) = -T_CtoI_0.block(0, 0, 3, 3).transpose() * T_CtoI_0.block(0, 3, 3, 1);

    params.camera_fisheye[0] = false;
    params.camera_intrinsics[0] = intr0;
    params.camera_extrinsics[0] = extr0;
    params.camera_wh[0] = {width, height};

    if (use_stereo) {
        // Exact stereo chain from p_C1 = R_1to0 * p_C0 + t_1to0:
        // p_I = (R_C0toI * R_1to0^T) * p_C1 + (p_C0inI - R_C0toI * R_1to0^T * t_1to0)
        Eigen::Matrix3d R_C1toI = R_C0toI * R_1to0.transpose();
        Eigen::Vector3d p_C1inI = p_C0inI - R_C1toI * t_1to0;

        Eigen::Matrix4d T_CtoI_1 = Eigen::Matrix4d::Identity();
        T_CtoI_1.block<3, 3>(0, 0) = R_C1toI;
        T_CtoI_1.block<3, 1>(0, 3) = p_C1inI;

        Eigen::Matrix<double, 7, 1> extr1;
        extr1.block(0, 0, 4, 1) = rot_2_quat(T_CtoI_1.block(0, 0, 3, 3).transpose());
        extr1.block(4, 0, 3, 1) = -T_CtoI_1.block(0, 0, 3, 3).transpose() * T_CtoI_1.block(0, 3, 3, 1);

        params.camera_fisheye[1] = false;
        params.camera_intrinsics[1] = intr1;
        params.camera_extrinsics[1] = extr1;
        params.camera_wh[1] = {width, height};
    }

    // Official OpenVINS core adapted for 15Hz UVC stereo + 200Hz WitMotion MEMS IMU (auto-exposure + CLAHE + zero-shake stationary init)
    params.state_options.num_cameras = use_stereo ? 2 : 1;
    params.use_stereo = use_stereo;
    params.use_aruco = false;
    params.init_window_time = 0.65;
    params.init_imu_thresh = use_stereo ? 0.35 : 0.65;
    params.init_allow_stationary = use_stereo;
    params.dt_slam_delay = 0.30;

    // Dense low-threshold grid extraction + sharp 15x15 CLAHE KLT pyramid
    params.fast_threshold = 8;
    params.grid_x = 8;
    params.grid_y = 5;
    params.num_pts = 200;
    params.min_px_dist = 9;
    params.klt_pyr_levels = 5;
    params.klt_win_px = 15;
    params.klt_ransac_thresh_px = 1.0;

    // Near-desk (15cm) to indoor room-scale (12m) stereo triangulation & rolling-shutter pixel noise
    params.featinit_options.min_dist = 0.15;
    params.featinit_options.max_dist = 12.0;
    params.featinit_options.max_cond_number = 450.0;

    params.msckf_options.sigma_pix = 1.5;
    params.msckf_options.sigma_pix_sq = 1.5 * 1.5;
    params.msckf_options.chi2_multipler = 5;
    params.slam_options.sigma_pix = 1.5;
    params.slam_options.sigma_pix_sq = 1.5 * 1.5;
    params.slam_options.chi2_multipler = 5;

    // Rolling-shutter angular-rate pixel uncertainty (~22ms CMOS frame readout) & +45ms USB-UART IMU arrival delay headroom
    params.rolling_shutter_dt_sec = 0.022;
    params.max_slam_init_gyro_rad_s = 0.0;
    params.calib_dt_min_sec = -0.045;
    params.calib_dt_max_sec =  0.035;
    params.enable_rot_jump_guard = true;
    params.enable_stereo_anchor_reloc = use_stereo;

    // Hardware camera-to-IMU time offset & tightened bias random-walk so sparse intervals never corrupt bg_y / ba
    params.calib_camimu_dt = calibrated_camimu_dt;
    params.imu_noises.sigma_w  = 3.5000e-3;
    params.imu_noises.sigma_wb = 1.2000e-5;
    params.imu_noises.sigma_a  = 5.0000e-2;
    params.imu_noises.sigma_ab = 2.0000e-4;

    // 15Hz UVC stereo short sliding window: 9 clones = 0.60s (promotes SLAM landmarks in 10 frames instead of 16)
    params.state_options.imu_avg = true;
    params.state_options.do_fej = true;
    params.state_options.use_rk4_integration = true;
    params.state_options.do_calib_camera_pose = false;
    params.state_options.do_calib_camera_intrinsics = false;
    params.state_options.do_calib_camera_timeoffset = true;
    params.state_options.max_clone_size = 9;
    params.state_options.max_slam_features = 50;
    params.state_options.max_slam_in_update = 25;
    params.state_options.max_msckf_in_update = 45;
    params.state_options.feat_rep_slam = LandmarkRepresentation::from_string("ANCHORED_FULL_INVERSE_DEPTH");

    // Calibrated live WitMotion + 640x480 UVC stereo ZUPT & blank-wall auto-recovery
    params.use_zupt = true;
    params.zupt_options.max_median_disparity_px = 0.65;
    params.zupt_options.max_p75_disparity_px    = 1.00;
    params.zupt_options.max_gyro_mean_rad_s     = 0.065;
    params.zupt_options.max_gyro_std_rad_s      = 0.045;
    params.zupt_options.max_accel_std_mps2      = 0.35;
    params.zupt_options.max_gravity_err_mps2    = 0.62;
    params.use_watchdog_reset = true;
    return params;
}

// ============================================================================
// 3. Real-Time OpenCV Dashboard Renderer (KLT Tracks + ENU Top-Down + HUD)
// ============================================================================
Eigen::Vector3d rot_wb_to_rpy_deg(const Eigen::Matrix3d& R_wb) {
    const double rad2deg = 180.0 / M_PI;
    double roll  = std::atan2(R_wb(2, 1), R_wb(2, 2)) * rad2deg;
    double pitch = std::asin(std::clamp(-R_wb(2, 0), -1.0, 1.0)) * rad2deg;
    double yaw   = std::atan2(R_wb(1, 0), R_wb(0, 0)) * rad2deg;
    return Eigen::Vector3d(roll, pitch, yaw);
}

// Extracts Camera-Rig Right-Forward-Up orientation R_BtoG in World ENU
// (+X_B = Cam0 Right, +Y_B = Cam0 Forward, +Z_B = Cam0 Up) and camera-centric RPY (deg):
//   - Upright level facing forward => Roll = 0, Pitch = 0, Yaw = 0
//   - Pitch (+): tilting lenses UP (nose up +, nose down -)
//   - Roll  (+): tilting clockwise / right side down (+)
//   - Yaw   (+): turning left / CCW from above (+)
void extract_cam_rig_pose_and_rpy(
    const State* st,
    bool is_init,
    Eigen::Matrix3d& out_R_BtoG,
    Eigen::Vector3d& out_rpy_deg
) {
    out_R_BtoG = Eigen::Matrix3d::Identity();
    out_rpy_deg = Eigen::Vector3d::Zero();
    if (!is_init || st == nullptr || st->_imu == nullptr) {
        return;
    }

    const Eigen::Matrix3d R_ItoG = st->_imu->Rot().transpose();
    Eigen::Matrix3d R_C0toI = Eigen::Matrix3d::Identity();
    auto it_calib = st->_calib_IMUtoCAM.find(0);
    if (it_calib != st->_calib_IMUtoCAM.end() && it_calib->second != nullptr) {
        R_C0toI = it_calib->second->Rot().transpose();
    }

    Eigen::Matrix3d R_BtoC0;
    R_BtoC0 << 1.0,  0.0,  0.0,
               0.0,  0.0, -1.0,
               0.0,  1.0,  0.0;

    out_R_BtoG = R_ItoG * R_C0toI * R_BtoC0;

    // Intrinsic Z-X-Y decomposition: R_BtoG = Rz(yaw) * Rx(pitch) * Ry(roll)
    const double rad2deg = 180.0 / M_PI;
    const double sin_p = std::clamp(out_R_BtoG(2, 1), -1.0, 1.0);
    const double pitch = std::asin(sin_p) * rad2deg;
    double roll = 0.0;
    double yaw  = 0.0;
    if (std::abs(sin_p) < 0.999999) {
        roll = std::atan2(-out_R_BtoG(2, 0), out_R_BtoG(2, 2)) * rad2deg;
        yaw  = std::atan2(-out_R_BtoG(0, 1), out_R_BtoG(1, 1)) * rad2deg;
    } else {
        roll = 0.0;
        yaw  = std::atan2(out_R_BtoG(1, 0), out_R_BtoG(0, 0)) * rad2deg;
    }
    out_rpy_deg = Eigen::Vector3d(roll, pitch, yaw);
}

class OpenVinsDashboard {
public:
    static constexpr const char* kWinTitle = "OpenVINS Stereo+IMU Live Visualizer";

    void reset() {
        est_path_.clear();
        gt_path_.clear();
        has_gt_origin_ = false;
    }

    static void on_mouse(int event, int x, int y, int flags, void* userdata) {
        auto* self = static_cast<OpenVinsDashboard*>(userdata);
        if (!self) return;
        const cv::Rect map_rect(572, 56, 420, 420);
        if (event == cv::EVENT_LBUTTONDOWN && map_rect.contains(cv::Point(x, y))) {
            self->dragging_ = true;
            self->last_mx_ = x;
            self->last_my_ = y;
        } else if (event == cv::EVENT_LBUTTONUP) {
            self->dragging_ = false;
        } else if (event == cv::EVENT_MOUSEMOVE && self->dragging_) {
            self->orbit_yaw_deg_   += (x - self->last_mx_) * 0.45;
            self->orbit_pitch_deg_  = std::clamp(self->orbit_pitch_deg_ + (y - self->last_my_) * 0.35, 8.0, 85.0);
            self->last_mx_ = x;
            self->last_my_ = y;
        } else if (event == cv::EVENT_RBUTTONDOWN && map_rect.contains(cv::Point(x, y))) {
            self->orbit_yaw_deg_ = -42.0;
            self->orbit_pitch_deg_ = 32.0;
            self->zoom_ = 1.0;
        } else if (event == cv::EVENT_MOUSEWHEEL && map_rect.contains(cv::Point(x, y))) {
            int delta = cv::getMouseWheelDelta(flags);
            if (delta > 0) self->zoom_ = std::min(4.0, self->zoom_ * 1.15);
            else if (delta < 0) self->zoom_ = std::max(0.3, self->zoom_ / 1.15);
        }
    }

    void push_imu_sample(const Eigen::Vector3d& acc, const Eigen::Vector3d& gyro) {
        acc_hist_.push_back(acc);
        gyro_hist_.push_back(gyro);
        if (acc_hist_.size() > 180) acc_hist_.pop_front();
        if (gyro_hist_.size() > 180) gyro_hist_.pop_front();
    }

    cv::Mat build_canvas(
        VioManager& sys,
        const std::string& mode_label,
        int frame_idx,
        double proc_ms,
        double fps,
        int imu_cnt,
        const Eigen::Vector3d* gt_pos_raw = nullptr
    ) {
        const int W = 1280, H = 560;
        cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(22, 24, 29));

        // 1. Left Panel (540 x 420): Stereo Pair + Live IMU Oscilloscope (or Single Cam View)
        cv::Rect cam_rect(16, 56, 540, 420);
        cv::rectangle(canvas, cam_rect, cv::Scalar(48, 52, 62), 1);

        cv::Mat img_tracks;
        if (sys.get_track_feat() != nullptr) {
            sys.get_track_feat()->display_history(img_tracks, 255, 220, 40, 40, 235, 110);
        }
        if (!img_tracks.empty()) {
            const bool is_sbs_stereo = (img_tracks.cols >= 2 * 600 && img_tracks.rows <= 600);
            if (is_sbs_stereo && !acc_hist_.empty()) {
                // Top: Full Side-by-Side Stereo KLT Tracks [CAM:0 Left | CAM:1 Right]
                cv::Rect stereo_rect(16, 56, 540, 202);
                cv::Mat resized;
                cv::resize(img_tracks, resized, stereo_rect.size());
                if (resized.channels() == 1) cv::cvtColor(resized, resized, cv::COLOR_GRAY2BGR);
                resized.copyTo(canvas(stereo_rect));
                cv::line(canvas, cv::Point(16 + 270, 56), cv::Point(16 + 270, 56 + 202), cv::Scalar(90, 210, 255), 1);
                cv::rectangle(canvas, stereo_rect, cv::Scalar(65, 72, 85), 1);

                // Bottom: Real-Time 200Hz IMU Waveform Monitor (Acc & Gyro)
                cv::Rect imu_rect(16, 266, 540, 210);
                cv::rectangle(canvas, imu_rect, cv::Scalar(28, 31, 38), cv::FILLED);
                cv::rectangle(canvas, imu_rect, cv::Scalar(65, 72, 85), 1);

                const Eigen::Vector3d& cur_a = acc_hist_.back();
                const Eigen::Vector3d& cur_w = gyro_hist_.back();
                const double g_norm = cur_a.norm();
                const double w_degs = cur_w.norm() * (180.0 / M_PI);
                cv::putText(canvas,
                            cv::format("IMU 200Hz | |a|=%.2f m/s^2 [%+.1f,%+.1f,%+.1f] | |w|=%.1f deg/s",
                                       g_norm, cur_a.x(), cur_a.y(), cur_a.z(), w_degs),
                            cv::Point(imu_rect.x + 10, imu_rect.y + 20),
                            cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(200, 215, 230), 1, cv::LINE_AA);

                // Acc sub-plot (top half of imu_rect, range [-16, +16] m/s^2)
                int ax0 = imu_rect.x + 8, aw = imu_rect.width - 16;
                int ay_mid = imu_rect.y + 72, ah_half = 38;
                cv::line(canvas, cv::Point(ax0, ay_mid), cv::Point(ax0 + aw, ay_mid), cv::Scalar(48, 52, 62), 1);
                // Gyro sub-plot (bottom half of imu_rect, range [-4, +4] rad/s)
                int gy_mid = imu_rect.y + 162, gh_half = 36;
                cv::line(canvas, cv::Point(ax0, gy_mid), cv::Point(ax0 + aw, gy_mid), cv::Scalar(48, 52, 62), 1);
                cv::putText(canvas, "Acc(XYZ)", cv::Point(ax0 + 4, ay_mid - ah_half + 12),
                            cv::FONT_HERSHEY_SIMPLEX, 0.36, cv::Scalar(140, 150, 165), 1, cv::LINE_AA);
                cv::putText(canvas, "Gyro(XYZ)", cv::Point(ax0 + 4, gy_mid - gh_half + 12),
                            cv::FONT_HERSHEY_SIMPLEX, 0.36, cv::Scalar(140, 150, 165), 1, cv::LINE_AA);

                const cv::Scalar cols[3] = {cv::Scalar(80, 95, 255), cv::Scalar(90, 235, 120), cv::Scalar(255, 190, 70)};
                const size_t n = acc_hist_.size();
                for (size_t i = 1; i < n; ++i) {
                    int x0 = ax0 + static_cast<int>((i - 1) * aw / 180.0);
                    int x1 = ax0 + static_cast<int>(i * aw / 180.0);
                    for (int c = 0; c < 3; ++c) {
                        int ya0 = ay_mid - static_cast<int>(std::clamp(acc_hist_[i - 1](c) / 16.0, -1.0, 1.0) * ah_half);
                        int ya1 = ay_mid - static_cast<int>(std::clamp(acc_hist_[i](c) / 16.0, -1.0, 1.0) * ah_half);
                        cv::line(canvas, cv::Point(x0, ya0), cv::Point(x1, ya1), cols[c], 1, cv::LINE_AA);

                        int yg0 = gy_mid - static_cast<int>(std::clamp(gyro_hist_[i - 1](c) / 4.0, -1.0, 1.0) * gh_half);
                        int yg1 = gy_mid - static_cast<int>(std::clamp(gyro_hist_[i](c) / 4.0, -1.0, 1.0) * gh_half);
                        cv::line(canvas, cv::Point(x0, yg0), cv::Point(x1, yg1), cols[c], 1, cv::LINE_AA);
                    }
                }
            } else {
                cv::Mat view0 = img_tracks;
                if (img_tracks.rows >= 2 * 360 && img_tracks.cols <= 900) {
                    view0 = img_tracks.rowRange(0, img_tracks.rows / 2);
                } else if (is_sbs_stereo) {
                    // Show side-by-side stereo pair centered in cam_rect
                    cv::Rect srect(16, 155, 540, 202);
                    cv::Mat sres;
                    cv::resize(img_tracks, sres, srect.size());
                    if (sres.channels() == 1) cv::cvtColor(sres, sres, cv::COLOR_GRAY2BGR);
                    sres.copyTo(canvas(srect));
                    view0 = cv::Mat();
                }
                if (!view0.empty()) {
                    cv::Mat resized;
                    cv::resize(view0, resized, cam_rect.size());
                    if (resized.channels() == 1) cv::cvtColor(resized, resized, cv::COLOR_GRAY2BGR);
                    resized.copyTo(canvas(cam_rect));
                }
            }
        } else {
            cv::putText(canvas, "Simulation Feature Stream (No Raw Image)",
                        cv::Point(cam_rect.x + 65, cam_rect.y + 200),
                        cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(160, 170, 185), 1, cv::LINE_AA);
        }

        // Extract State
        State* st = sys.get_state();
        const bool is_init = sys.initialized();
        Eigen::Vector3d pos = st->_imu->pos();
        Eigen::Vector3d vel = st->_imu->vel();
        Eigen::Matrix3d R_CamRigToG = Eigen::Matrix3d::Identity();
        Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
        extract_cam_rig_pose_and_rpy(st, is_init, R_CamRigToG, rpy);
        Eigen::Vector3d bg = st->_imu->bias_g();
        Eigen::Vector3d ba = st->_imu->bias_a();

        double ate_cm = -1.0;
        if (is_init) {
            if (est_path_.empty() || (pos - est_path_.back()).norm() > 0.002) {
                est_path_.push_back(pos);
                if (est_path_.size() > 4000) est_path_.pop_front();
            }
            if (gt_pos_raw != nullptr) {
                if (!has_gt_origin_) {
                    gt_origin_ = *gt_pos_raw - pos;
                    has_gt_origin_ = true;
                }
                Eigen::Vector3d gt_aligned = *gt_pos_raw - gt_origin_;
                gt_path_.push_back(gt_aligned);
                if (gt_path_.size() > 4000) gt_path_.pop_front();
                ate_cm = (pos - gt_aligned).norm() * 100.0;
            }
        }

        // 2. Center Panel (420 x 420): Interactive 3D Orbit View / 2D Top-Down ENU
        cv::Rect map_rect(572, 56, 420, 420);
        cv::rectangle(canvas, map_rect, cv::Scalar(30, 33, 40), cv::FILLED);

        double min_x = -0.8, max_x = 0.8, min_y = -0.8, max_y = 0.8, min_z = -0.5, max_z = 0.5;
        for (const auto& p : est_path_) {
            min_x = std::min(min_x, p.x() - 0.4); max_x = std::max(max_x, p.x() + 0.4);
            min_y = std::min(min_y, p.y() - 0.4); max_y = std::max(max_y, p.y() + 0.4);
            min_z = std::min(min_z, p.z() - 0.3); max_z = std::max(max_z, p.z() + 0.3);
        }
        for (const auto& p : gt_path_) {
            min_x = std::min(min_x, p.x() - 0.4); max_x = std::max(max_x, p.x() + 0.4);
            min_y = std::min(min_y, p.y() - 0.4); max_y = std::max(max_y, p.y() + 0.4);
            min_z = std::min(min_z, p.z() - 0.3); max_z = std::max(max_z, p.z() + 0.3);
        }
        double span = std::max({1.6, max_x - min_x, max_y - min_y, max_z - min_z}) / zoom_;
        Eigen::Vector3d center_w(0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.5 * (min_z + max_z));

        // Clip drawing strictly inside map_rect ROI
        cv::Mat map_roi = canvas(map_rect);
        const double scale_px = 310.0 / span;

        const double deg2rad = M_PI / 180.0;
        const double yaw_r = orbit_yaw_deg_ * deg2rad;
        const double pit_r = orbit_pitch_deg_ * deg2rad;
        const double cy = std::cos(yaw_r), sy = std::sin(yaw_r);
        const double cp = std::cos(pit_r), sp = std::sin(pit_r);

        auto proj3d = [&](const Eigen::Vector3d& pw) -> cv::Point {
            Eigen::Vector3d d = pw - center_w;
            if (!view_3d_) {
                int px = static_cast<int>(map_rect.width * 0.5 + d.x() * scale_px);
                int py = static_cast<int>(map_rect.height * 0.5 - d.y() * scale_px);
                return cv::Point(px, py);
            }
            double rx =  cy * d.x() + sy * d.y();
            double ry = -sy * d.x() + cy * d.y();
            double sx = rx;
            double sy_scr = ry * sp + d.z() * cp;
            int px = static_cast<int>(map_rect.width * 0.5 + sx * scale_px);
            int py = static_cast<int>(map_rect.height * 0.52 - sy_scr * scale_px);
            return cv::Point(px, py);
        };

        // Ground Grid on Z = 0
        double grid_step = (span <= 2.5) ? 0.25 : ((span <= 8.0) ? 0.5 : 1.0);
        int g_steps = 5;
        double gx0 = std::round(center_w.x() / grid_step) * grid_step;
        double gy0 = std::round(center_w.y() / grid_step) * grid_step;
        for (int k = -g_steps; k <= g_steps; ++k) {
            double gx = gx0 + k * grid_step;
            double gy = gy0 + k * grid_step;
            cv::line(map_roi,
                     proj3d(Eigen::Vector3d(gx, gy0 - g_steps * grid_step, 0.0)),
                     proj3d(Eigen::Vector3d(gx, gy0 + g_steps * grid_step, 0.0)),
                     cv::Scalar(44, 48, 56), 1, cv::LINE_AA);
            cv::line(map_roi,
                     proj3d(Eigen::Vector3d(gx0 - g_steps * grid_step, gy, 0.0)),
                     proj3d(Eigen::Vector3d(gx0 + g_steps * grid_step, gy, 0.0)),
                     cv::Scalar(44, 48, 56), 1, cv::LINE_AA);
        }

        // World Origin RGB Axes (length = 0.18 * span)
        double w_ax = 0.14 * span;
        cv::Point wo = proj3d(Eigen::Vector3d::Zero());
        cv::line(map_roi, wo, proj3d(Eigen::Vector3d(w_ax, 0, 0)), cv::Scalar(70, 80, 170), 1, cv::LINE_AA);
        cv::line(map_roi, wo, proj3d(Eigen::Vector3d(0, w_ax, 0)), cv::Scalar(70, 160, 80), 1, cv::LINE_AA);
        if (view_3d_) {
            cv::line(map_roi, wo, proj3d(Eigen::Vector3d(0, 0, w_ax)), cv::Scalar(170, 120, 60), 1, cv::LINE_AA);
        }

        // Draw SLAM + MSCKF 3D features
        cv::Rect local_bounds(0, 0, map_rect.width, map_rect.height);
        for (const auto& f : sys.get_good_features_MSCKF()) {
            cv::Point pt = proj3d(f);
            if (local_bounds.contains(pt)) cv::circle(map_roi, pt, 2, cv::Scalar(115, 140, 165), cv::FILLED);
        }
        for (const auto& f : sys.get_features_SLAM()) {
            cv::Point pt = proj3d(f);
            if (local_bounds.contains(pt)) cv::circle(map_roi, pt, 3, cv::Scalar(55, 200, 255), cv::FILLED);
        }

        // Draw GT trajectory & Estimate trajectory (with ground shadow in 3D mode)
        for (size_t i = 1; i < gt_path_.size(); ++i) {
            cv::line(map_roi, proj3d(gt_path_[i - 1]), proj3d(gt_path_[i]), cv::Scalar(150, 155, 165), 1, cv::LINE_AA);
        }
        if (view_3d_) {
            for (size_t i = 1; i < est_path_.size(); ++i) {
                Eigen::Vector3d s0(est_path_[i - 1].x(), est_path_[i - 1].y(), 0.0);
                Eigen::Vector3d s1(est_path_[i].x(), est_path_[i].y(), 0.0);
                cv::line(map_roi, proj3d(s0), proj3d(s1), cv::Scalar(50, 75, 60), 1, cv::LINE_AA);
            }
        }
        for (size_t i = 1; i < est_path_.size(); ++i) {
            cv::line(map_roi, proj3d(est_path_[i - 1]), proj3d(est_path_[i]), cv::Scalar(80, 245, 150), 2, cv::LINE_AA);
        }

        // Draw Live 3D Camera Pose Triad (Red=Right, Green=Forward, Blue=Up)
        if (is_init) {
            double ax_len = 0.11 * span;
            cv::Point pc = proj3d(pos);
            cv::Point px_tip = proj3d(pos + R_CamRigToG * Eigen::Vector3d(ax_len, 0.0, 0.0));
            cv::Point py_tip = proj3d(pos + R_CamRigToG * Eigen::Vector3d(0.0, ax_len, 0.0));
            cv::Point pz_tip = proj3d(pos + R_CamRigToG * Eigen::Vector3d(0.0, 0.0, ax_len));
            cv::arrowedLine(map_roi, pc, px_tip, cv::Scalar(70, 85, 255), 2, cv::LINE_AA, 0, 0.25);
            cv::arrowedLine(map_roi, pc, py_tip, cv::Scalar(85, 240, 105), 2, cv::LINE_AA, 0, 0.25);
            cv::arrowedLine(map_roi, pc, pz_tip, cv::Scalar(255, 185, 55), 2, cv::LINE_AA, 0, 0.25);
            cv::circle(map_roi, pc, 4, cv::Scalar(255, 255, 255), cv::FILLED);
        }
        cv::rectangle(canvas, map_rect, cv::Scalar(65, 72, 85), 1);

        // Titles
        cv::putText(canvas, "OpenVINS Native Windows C++17 (ROS-Free) | " + mode_label,
                    cv::Point(16, 34), cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(235, 240, 245), 2, cv::LINE_AA);
        cv::putText(canvas,
                    (view_3d_ ? "3D Pose & Trajectory (Drag to Orbit, span=" : "2D Top-Down ENU (X-Y, span=") +
                        cv::format("%.1fm)", span),
                    cv::Point(578, 468), cv::FONT_HERSHEY_SIMPLEX, 0.44, cv::Scalar(175, 185, 198), 1, cv::LINE_AA);

        // 3. Right Panel: Telemetry HUD
        int rx = 1008, ry = 76;
        auto draw_kv = [&](const std::string& txt, cv::Scalar col = cv::Scalar(215, 222, 230)) {
            cv::putText(canvas, txt, cv::Point(rx, ry), cv::FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv::LINE_AA);
            ry += 27;
        };

        const bool is_zupt = is_init && sys.is_zupt_active();
        const char* state_str = !is_init
            ? "INITIALIZING..."
            : (is_zupt ? "STATIONARY (ZUPT)" : "TRACKING (MSCKF)");
        const cv::Scalar state_col = !is_init
            ? cv::Scalar(60, 200, 255)
            : (is_zupt ? cv::Scalar(235, 225, 80) : cv::Scalar(80, 245, 130));
        draw_kv(std::string("State : ") + state_str, state_col);
        draw_kv(cv::format("Frame : %d  (IMUs: %d)", frame_idx, imu_cnt));
        draw_kv(cv::format("Speed : %.1f FPS (%.2f ms)", fps, proc_ms), cv::Scalar(100, 230, 255));
        ry += 6;
        draw_kv(cv::format("Pos X : %+7.3f m", pos.x()));
        draw_kv(cv::format("Pos Y : %+7.3f m", pos.y()));
        draw_kv(cv::format("Pos Z : %+7.3f m", pos.z()));
        ry += 6;
        draw_kv(cv::format("Roll  : %+6.1f deg", rpy.x()));
        draw_kv(cv::format("Pitch : %+6.1f deg", rpy.y()));
        draw_kv(cv::format("Yaw   : %+6.1f deg", rpy.z()));
        ry += 6;
        draw_kv(cv::format("|Vel| : %6.3f m/s", vel.norm()));
        draw_kv(cv::format("bg    : [%.3f, %.3f, %.3f]", bg.x(), bg.y(), bg.z()), cv::Scalar(160, 170, 185));
        draw_kv(cv::format("ba    : [%.2f, %.2f, %.2f]", ba.x(), ba.y(), ba.z()), cv::Scalar(160, 170, 185));
        draw_kv(cv::format("SLAM  : %d pts | Clones: %d",
                           static_cast<int>(st->_features_SLAM.size()),
                           static_cast<int>(st->_clones_IMU.size())));
        if (ate_cm >= 0.0) {
            draw_kv(cv::format("ATE   : %.2f cm", ate_cm), cv::Scalar(90, 250, 190));
        }
        cv::putText(canvas, "Mouse Drag: Orbit 3D | Wheel: Zoom | 'v': 3D/2D | 'r': Clear Path | 'q'/ESC: Exit",
                    cv::Point(16, 535), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(155, 168, 185), 1, cv::LINE_AA);
        return canvas;
    }

    bool render(
        VioManager& sys,
        const std::string& mode_label,
        int frame_idx,
        double proc_ms,
        double fps,
        int imu_cnt,
        const Eigen::Vector3d* gt_pos_raw = nullptr,
        cv::Mat* out_canvas = nullptr
    ) {
        if (!window_init_) {
            cv::namedWindow(kWinTitle, cv::WINDOW_NORMAL);
            cv::resizeWindow(kWinTitle, 1360, 620);
            cv::setMouseCallback(kWinTitle, &OpenVinsDashboard::on_mouse, this);
            window_init_ = true;
        }
        cv::Mat canvas = build_canvas(sys, mode_label, frame_idx, proc_ms, fps, imu_cnt, gt_pos_raw);
        if (out_canvas != nullptr) *out_canvas = canvas;
        cv::imshow(kWinTitle, canvas);
#ifdef _WIN32
        if (shown_frames_ < 3) {
            HWND hwnd = FindWindowA(NULL, kWinTitle);
            if (hwnd != NULL) {
                ShowWindow(hwnd, SW_RESTORE);
                ShowWindow(hwnd, SW_SHOWNORMAL);
                SetForegroundWindow(hwnd);
                shown_frames_++;
            }
        }
#endif
        int key = cv::waitKey(1) & 0xFF;
        if (key == 'r' || key == 'R') reset();
        if (key == 'v' || key == 'V') view_3d_ = !view_3d_;
        return !(key == 'q' || key == 'Q' || key == 27);
    }

private:
    std::deque<Eigen::Vector3d> est_path_;
    std::deque<Eigen::Vector3d> gt_path_;
    std::deque<Eigen::Vector3d> acc_hist_;
    std::deque<Eigen::Vector3d> gyro_hist_;
    bool has_gt_origin_ = false;
    Eigen::Vector3d gt_origin_ = Eigen::Vector3d::Zero();
    bool window_init_ = false;
    int shown_frames_ = 0;
    bool view_3d_ = true;
    bool dragging_ = false;
    int last_mx_ = 0, last_my_ = 0;
    double orbit_yaw_deg_ = -42.0;
    double orbit_pitch_deg_ = 32.0;
    double zoom_ = 1.0;
};

// ============================================================================
// 4. EuRoC Dataset Loader Helpers
// ============================================================================
struct EurocImuRow {
    double ts_sec;
    Eigen::Vector3d wm;
    Eigen::Vector3d am;
};

std::vector<std::pair<double, std::string>> load_euroc_cam_csv(const std::string& csv_path) {
    std::vector<std::pair<double, std::string>> out;
    std::ifstream f(csv_path);
    if (!f.is_open()) return out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string ts_str, fname;
        if (std::getline(ss, ts_str, ',') && std::getline(ss, fname)) {
            while (!fname.empty() && (fname.back() == '\r' || fname.back() == '\n' || fname.back() == ' '))
                fname.pop_back();
            out.emplace_back(std::stod(ts_str) * 1e-9, fname);
        }
    }
    return out;
}

std::vector<EurocImuRow> load_euroc_imu_csv(const std::string& csv_path) {
    std::vector<EurocImuRow> out;
    std::ifstream f(csv_path);
    if (!f.is_open()) return out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string tok;
        double vals[7];
        int idx = 0;
        while (idx < 7 && std::getline(ss, tok, ',')) {
            vals[idx++] = std::stod(tok);
        }
        if (idx == 7) {
            EurocImuRow r;
            r.ts_sec = vals[0] * 1e-9;
            r.wm = Eigen::Vector3d(vals[1], vals[2], vals[3]);
            r.am = Eigen::Vector3d(vals[4], vals[5], vals[6]);
            out.push_back(r);
        }
    }
    return out;
}

// O(log N) fast lookup in sorted gt_states map (replaces O(N) linear scan in DatasetReader::get_gt_state)
bool get_gt_state_fast(
    double timestep,
    Eigen::Matrix<double, 17, 1>& imustate,
    const std::map<double, Eigen::Matrix<double, 17, 1>>& gt_states
) {
    if (gt_states.empty()) return false;
    auto it = gt_states.lower_bound(timestep);
    auto best_it = it;
    if (it == gt_states.end()) {
        best_it = std::prev(it);
    } else if (it != gt_states.begin()) {
        auto prev_it = std::prev(it);
        if (std::abs(prev_it->first - timestep) < std::abs(it->first - timestep)) {
            best_it = prev_it;
        }
    }
    if (std::abs(best_it->first - timestep) >= 0.015) {
        return false;
    }
    const Eigen::Matrix<double, 17, 1>& state = best_it->second;
    imustate(0, 0)  = best_it->first;
    imustate(1, 0)  = state(5, 0); // JPL q_GtoI (qx, qy, qz, qw)
    imustate(2, 0)  = state(6, 0);
    imustate(3, 0)  = state(7, 0);
    imustate(4, 0)  = state(4, 0);
    imustate(5, 0)  = state(1, 0); // pos
    imustate(6, 0)  = state(2, 0);
    imustate(7, 0)  = state(3, 0);
    imustate(8, 0)  = state(8, 0); // vel
    imustate(9, 0)  = state(9, 0);
    imustate(10, 0) = state(10, 0);
    imustate(11, 0) = state(11, 0); // bg
    imustate(12, 0) = state(12, 0);
    imustate(13, 0) = state(13, 0);
    imustate(14, 0) = state(14, 0); // ba
    imustate(15, 0) = state(15, 0);
    imustate(16, 0) = state(16, 0);
    return true;
}

std::string resolve_default_outputs_dir(int argc, char** argv) {
    if (argc > 0 && argv[0] != nullptr) {
        std::string a0(argv[0]);
        for (char& c : a0) if (c == '\\') c = '/';
        size_t pos = a0.find("/build_win/");
        if (pos != std::string::npos) {
            return a0.substr(0, pos) + "/outputs";
        }
        size_t slash = a0.find_last_of('/');
        if (slash != std::string::npos) {
            return a0.substr(0, slash) + "/../../outputs";
        }
    }
    return "outputs";
}

int run_robustness_self_test() {
    std::printf("======================================================================\n");
    std::printf("[SelfTest] Running Live-Pipeline ZUPT & Lockout Recovery Verification\n");
    std::printf("======================================================================\n");

    VioManagerOptions params = make_live_custom_params(true, 640, 480);
    VioManager sys(params);

    // Camera-0 & Camera-1 extrinsics from loaded params
    auto get_T_ItoC = [&](size_t cid) {
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        T.block<3, 3>(0, 0) = quat_2_Rot(params.camera_extrinsics.at(cid).block<4, 1>(0, 0));
        T.block<3, 1>(0, 3) = params.camera_extrinsics.at(cid).block<3, 1>(4, 0);
        return T;
    };
    const Eigen::Matrix4d T_ItoC0 = get_T_ItoC(0);
    const Eigen::Matrix4d T_ItoC1 = get_T_ItoC(1);
    const Eigen::VectorXd intr0 = params.camera_intrinsics.at(0);
    const Eigen::VectorXd intr1 = params.camera_intrinsics.at(1);

    // Upright initial pose: Cam0 facing +Y_G, +X_C0 = +X_G, +Y_C0 (down) = -Z_G
    Eigen::Matrix3d R_GtoC0_init;
    R_GtoC0_init << 1.0,  0.0,  0.0,
                    0.0,  0.0, -1.0,
                    0.0,  1.0,  0.0;
    Eigen::Matrix3d R_GtoI_init = T_ItoC0.block<3, 3>(0, 0).transpose() * R_GtoC0_init;

    Eigen::Matrix<double, 17, 1> init_state = Eigen::Matrix<double, 17, 1>::Zero();
    init_state(0, 0) = 0.0;
    init_state.block<4, 1>(1, 0) = rot_2_quat(R_GtoI_init);
    sys.initialize_with_gt(init_state);

    // Generate deterministic 3D textured wall/desk points in front of initial rig (+Y_G = 1.1..1.8m)
    std::vector<Eigen::Vector3d> world_pts;
    for (int iy = -7; iy <= 7; ++iy) {
        for (int ix = -10; ix <= 10; ++ix) {
            double x = ix * 0.055 + 0.013 * ((iy % 2 == 0) ? 1.0 : -1.0);
            double z = iy * 0.045;
            double y = 1.25 + 0.18 * std::sin(ix * 0.7 + iy * 0.5);
            world_pts.emplace_back(x, y, z);
        }
    }

    auto render_stereo = [&](const Eigen::Matrix3d& R_GtoI, const Eigen::Vector3d& p_IinG,
                             bool blank_wall, cv::Mat& out0, cv::Mat& out1) {
        out0 = cv::Mat(480, 640, CV_8UC1, cv::Scalar(185));
        out1 = cv::Mat(480, 640, CV_8UC1, cv::Scalar(185));
        if (blank_wall) return;

        auto draw_cam = [&](const Eigen::Matrix4d& T_ItoC, const Eigen::VectorXd& intr, cv::Mat& img) {
            Eigen::Matrix3d R_ItoC = T_ItoC.block<3, 3>(0, 0);
            Eigen::Vector3d p_IinC = T_ItoC.block<3, 1>(0, 3);
            Eigen::Matrix3d R_GtoC = R_ItoC * R_GtoI;
            for (size_t k = 0; k < world_pts.size(); ++k) {
                Eigen::Vector3d p_CinC = R_GtoC * (world_pts[k] - p_IinG) + p_IinC;
                if (p_CinC.z() <= 0.2) continue;
                double u = intr(0) * (p_CinC.x() / p_CinC.z()) + intr(2);
                double v = intr(1) * (p_CinC.y() / p_CinC.z()) + intr(3);
                int iu = static_cast<int>(std::lround(u));
                int iv = static_cast<int>(std::lround(v));
                if (iu >= 12 && iu < 628 && iv >= 12 && iv < 468) {
                    int r_outer = 5 + static_cast<int>(k % 5);
                    int shade = (k % 2 == 0) ? 30 : 240;
                    cv::circle(img, cv::Point(iu, iv), r_outer + 3, cv::Scalar(120 + static_cast<int>((k * 37) % 60)), cv::FILLED);
                    cv::rectangle(img, cv::Point(iu - r_outer, iv - r_outer), cv::Point(iu + r_outer, iv + r_outer), cv::Scalar(shade), cv::FILLED);
                    cv::circle(img, cv::Point(iu + ((k % 3) - 1), iv), 2, cv::Scalar(255 - shade), cv::FILLED);
                }
            }
        };
        draw_cam(T_ItoC0, intr0, out0);
        draw_cam(T_ItoC1, intr1, out1);
    };

    const double dt_imu = 0.005;  // 200 Hz
    const double dt_cam = 0.064;  // 15.625 Hz
    double next_cam_t = dt_cam;

    int zupt_textured_cnt = 0;
    int zupt_blank_cnt = 0;
    double pos_err_after_phase_a = 999.0;
    double vel_after_phase_a = 999.0;
    double peak_outage_speed = 0.0;

    uint32_t rng = 1234567u;
    auto randn_approx = [&]() -> double {
        double s = 0.0;
        for (int k = 0; k < 6; ++k) {
            rng = 1664525u * rng + 1013904223u;
            s += (rng >> 8) * (1.0 / 16777216.0);
        }
        return (s - 3.0) * 1.41421356;
    };

    Eigen::Vector3d true_pos = Eigen::Vector3d::Zero();
    Eigen::Matrix3d true_R_GtoI = R_GtoI_init;

    for (int step = 1; step <= 3300; ++step) {
        const double t_imu = step * dt_imu;
        Eigen::Vector3d wm_true = Eigen::Vector3d::Zero();
        Eigen::Vector3d a_world = Eigen::Vector3d::Zero();
        Eigen::Vector3d extra_accel_bias(0.035, -0.025, 0.020); // unmodeled static tilt/thermal bias

        if (t_imu > 8.0 && t_imu <= 12.5) {
            // Phase B1: 4.5s blank-wall motion + severe unmodeled accel surge to force >1.5 m/s filter runaway
            double tau = t_imu - 8.0;
            wm_true = Eigen::Vector3d(0.22 * std::sin(3.5 * tau), 0.18 * std::cos(2.8 * tau), 0.15 * std::sin(2.0 * tau));
            extra_accel_bias = Eigen::Vector3d(0.42, -0.30, 0.15);
        } else if (t_imu > 12.5) {
            // Phase B2: Gentle real motion facing textured desk (so ZUPT stays OFF & MSCKF/SLAM must lock back on!)
            double tau = t_imu - 12.5;
            double vx = 0.06 * std::cos(1.5 * tau);
            double ax = -0.06 * 1.5 * std::sin(1.5 * tau);
            true_pos.x() = 0.06 / 1.5 * std::sin(1.5 * tau);
            a_world.x() = ax;
            (void)vx;
        }

        // Integrate true orientation during Phase B1
        if (wm_true.norm() > 1e-8) {
            true_R_GtoI = exp_so3(-wm_true * dt_imu) * true_R_GtoI;
        }
        if (t_imu > 12.5) {
            true_R_GtoI = R_GtoI_init;
        }

        Eigen::Vector3d wm_meas = wm_true + Eigen::Vector3d(randn_approx(), randn_approx(), randn_approx()) * 0.004;
        Eigen::Vector3d am_meas = true_R_GtoI * (a_world + Eigen::Vector3d(0.0, 0.0, 9.81))
                                + extra_accel_bias
                                + Eigen::Vector3d(randn_approx(), randn_approx(), randn_approx()) * 0.045;
        sys.feed_measurement_imu(t_imu, wm_meas, am_meas);

        const double cur_dt_off = sys.get_state()->_calib_dt_CAMtoIMU->value()(0);
        if (t_imu >= next_cam_t + cur_dt_off + 0.006) {
            const double tc = next_cam_t;
            const bool is_blank = (tc > 4.0 && tc <= 12.5);
            cv::Mat img0, img1;
            render_stereo(true_R_GtoI, true_pos, is_blank, img0, img1);
            sys.feed_measurement_stereo(tc, img0, img1, 0, 1);

            if (tc <= 4.0 && sys.is_zupt_active()) zupt_textured_cnt++;
            if (tc > 4.3 && tc <= 8.0 && sys.is_zupt_active()) zupt_blank_cnt++;
            if (std::abs(tc - 7.936) < 0.04) {
                pos_err_after_phase_a = sys.get_state()->_imu->pos().norm();
                vel_after_phase_a = sys.get_state()->_imu->vel().norm();
            }
            if (tc > 8.0 && tc <= 12.6) {
                peak_outage_speed = std::max(peak_outage_speed, sys.get_state()->_imu->vel().norm());
            }
            next_cam_t += dt_cam;
        }
    }

    const Eigen::Vector3d final_pos = sys.get_state()->_imu->pos();
    const Eigen::Vector3d final_vel = sys.get_state()->_imu->vel();
    const double final_pos_err = (final_pos - true_pos).norm();
    const int recov_cnt = sys.get_recovery_count();
    const int final_slam = static_cast<int>(sys.get_state()->_features_SLAM.size());

    std::printf("[SelfTest] Phase A (4s Textured Still + 4s Blank-Wall Still):\n");
    std::printf("           ZUPT Textured Frames = %d | ZUPT Blank-Wall Frames = %d\n", zupt_textured_cnt, zupt_blank_cnt);
    std::printf("           Pos Drift @ 8.0s     = %.4f m | |Vel| @ 8.0s = %.4f m/s\n", pos_err_after_phase_a, vel_after_phase_a);
    std::printf("[SelfTest] Phase B (4.5s Blank-Wall Runaway -> Textured Desk Return):\n");
    std::printf("           Peak Outage |Vel|    = %.3f m/s | Auto-Recoveries = %d | Final SLAM = %d\n",
                peak_outage_speed, recov_cnt, final_slam);
    std::printf("           Final Pos Error      = %.4f m   | Final |Vel|     = %.4f m/s\n", final_pos_err, final_vel.norm());

    const bool ok = (zupt_textured_cnt >= 40) &&
                    (zupt_blank_cnt >= 35) &&
                    (pos_err_after_phase_a < 0.025) &&
                    (vel_after_phase_a < 0.020) &&
                    ((recov_cnt >= 1 && recov_cnt <= 2) || final_pos_err < 0.03) &&
                    (final_slam >= 2) &&
                    (final_pos_err < 0.15) &&
                    (final_vel.norm() < 0.15);
    std::printf("[SelfTest] OVERALL RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int run_rotation_self_test() {
    std::printf("======================================================================\n");
    std::printf("[RotTest] Pure Yaw & Pitch Rotation Test (15.6Hz RS + -32ms UVC Delay)\n");
    std::printf("======================================================================\n");

    VioManagerOptions params = make_live_custom_params(true, 640, 480);
    VioManager sys(params);

    auto get_T_ItoC = [&](size_t cid) {
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        T.block<3, 3>(0, 0) = quat_2_Rot(params.camera_extrinsics.at(cid).block<4, 1>(0, 0));
        T.block<3, 1>(0, 3) = params.camera_extrinsics.at(cid).block<3, 1>(4, 0);
        return T;
    };
    const Eigen::Matrix4d T_ItoC0 = get_T_ItoC(0);
    const Eigen::Matrix4d T_ItoC1 = get_T_ItoC(1);
    const Eigen::VectorXd intr0 = params.camera_intrinsics.at(0);
    const Eigen::VectorXd intr1 = params.camera_intrinsics.at(1);

    Eigen::Matrix3d R_GtoC0_init;
    R_GtoC0_init << 1.0,  0.0,  0.0,
                    0.0,  0.0, -1.0,
                    0.0,  1.0,  0.0;
    const Eigen::Matrix3d R_GtoI_init = T_ItoC0.block<3, 3>(0, 0).transpose() * R_GtoC0_init;

    // 360-degree single-surface room wall features (non-overlapping -> zero T-junction occlusion artifacts)
    std::vector<Eigen::Vector3d> world_pts;
    for (int ia = -22; ia <= 22; ++ia) {
        for (int iz = -6; iz <= 7; ++iz) {
            double az = ia * (M_PI / 23.0) + ((iz % 2 == 0) ? 0.032 : -0.032);
            double r = 1.65 + 0.22 * std::cos(az * 2.0);
            double z = iz * 0.17;
            world_pts.emplace_back(r * std::sin(az), r * std::cos(az), z);
        }
    }

    // Store true orientation history for exact delayed + rolling-shutter row pose lookup
    struct PoseHist { double t; Eigen::Matrix3d R_GtoI; Eigen::Vector3d p_IinG; };
    std::vector<PoseHist> hist;
    hist.reserve(4500);
    auto lookup_pose = [&](double t_q, Eigen::Matrix3d& out_R, Eigen::Vector3d& out_p) {
        if (hist.empty()) { out_R = R_GtoI_init; out_p.setZero(); return; }
        if (t_q <= hist.front().t) { out_R = hist.front().R_GtoI; out_p = hist.front().p_IinG; return; }
        if (t_q >= hist.back().t)  { out_R = hist.back().R_GtoI;  out_p = hist.back().p_IinG;  return; }
        size_t lo = 0, hi = hist.size() - 1;
        while (lo + 1 < hi) {
            size_t mid = (lo + hi) / 2;
            if (hist[mid].t <= t_q) lo = mid;
            else hi = mid;
        }
        double a = (t_q - hist[lo].t) / std::max(1e-6, hist[hi].t - hist[lo].t);
        Eigen::Vector3d dth = log_so3(hist[hi].R_GtoI * hist[lo].R_GtoI.transpose());
        out_R = exp_so3(a * dth) * hist[lo].R_GtoI;
        out_p = (1.0 - a) * hist[lo].p_IinG + a * hist[hi].p_IinG;
    };

    const double true_uvc_dt = -0.016; // Realistic -16ms net Cam-IMU offset (10ms shift from -6.2ms YAML + 20ms RS)
    const double rs_readout  =  0.020; // 20ms top-to-bottom rolling-shutter readout

    auto distort_uv_f = [](const Eigen::VectorXd& intr, double xn, double yn, double& u_out, double& v_out) {
        const double r2 = xn * xn + yn * yn;
        const double r4 = r2 * r2;
        const double radial = 1.0 + intr(4) * r2 + intr(5) * r4;
        const double xd = xn * radial + 2.0 * intr(6) * xn * yn + intr(7) * (r2 + 2.0 * xn * xn);
        const double yd = yn * radial + intr(6) * (r2 + 2.0 * yn * yn) + 2.0 * intr(7) * xn * yn;
        u_out = intr(0) * xd + intr(2);
        v_out = intr(1) * yd + intr(3);
    };

    auto render_rs_stereo = [&](double tc, cv::Mat& out0, cv::Mat& out1) {
        out0 = cv::Mat(480, 640, CV_8UC1, cv::Scalar(165));
        out1 = cv::Mat(480, 640, CV_8UC1, cv::Scalar(165));
        Eigen::Matrix3d R_mid;
        Eigen::Vector3d p_mid;
        lookup_pose(tc + true_uvc_dt, R_mid, p_mid);

        auto draw_cam = [&](const Eigen::Matrix4d& T_ItoC, const Eigen::VectorXd& intr, cv::Mat& img) {
            Eigen::Matrix3d R_ItoC = T_ItoC.block<3, 3>(0, 0);
            Eigen::Vector3d p_IinC = T_ItoC.block<3, 1>(0, 3);
            for (size_t k = 0; k < world_pts.size(); ++k) {
                Eigen::Vector3d p_approx = (R_ItoC * R_mid) * (world_pts[k] - p_mid) + p_IinC;
                if (p_approx.z() <= 0.25) continue;
                double u_ap = 0.0, v_ap = 0.0;
                distort_uv_f(intr, p_approx.x() / p_approx.z(), p_approx.y() / p_approx.z(), u_ap, v_ap);
                double row_frac = std::clamp((v_ap - 240.0) / 480.0, -0.5, 0.5);
                Eigen::Matrix3d R_row;
                Eigen::Vector3d p_row;
                lookup_pose(tc + true_uvc_dt + row_frac * rs_readout, R_row, p_row);
                Eigen::Vector3d p_CinC = (R_ItoC * R_row) * (world_pts[k] - p_row) + p_IinC;
                if (p_CinC.z() <= 0.25) continue;
                double uf = 0.0, vf = 0.0;
                distort_uv_f(intr, p_CinC.x() / p_CinC.z(), p_CinC.y() / p_CinC.z(), uf, vf);
                if (uf >= 14.0 && uf < 626.0 && vf >= 14.0 && vf < 466.0) {
                    constexpr int kSub = 16; // shift=4 -> 1/16th pixel anti-aliased sub-pixel rendering
                    int rx = (3 + static_cast<int>((k * 7) % 5)) * kSub;
                    int ry = (3 + static_cast<int>((k * 13) % 5)) * kSub;
                    int su = static_cast<int>(std::lround(uf * kSub));
                    int sv = static_cast<int>(std::lround(vf * kSub));
                    int shade1 = 25 + static_cast<int>((k * 53) % 90);
                    int shade2 = 195 + static_cast<int>((k * 31) % 55);
                    if ((k % 2) == 1) std::swap(shade1, shade2);
                    cv::rectangle(img, cv::Point(su - rx, sv - ry), cv::Point(su + rx, sv + ry),
                                  cv::Scalar(shade1), cv::FILLED, cv::LINE_AA, 4);
                    int dx = (static_cast<int>((k * 11) % 5) - 2) * kSub;
                    int dy = (static_cast<int>((k * 17) % 5) - 2) * kSub;
                    cv::circle(img, cv::Point(su + dx, sv + dy), (2 + static_cast<int>(k % 2)) * kSub,
                               cv::Scalar(shade2), cv::FILLED, cv::LINE_AA, 4);
                }
            }
        };
        draw_cam(T_ItoC0, intr0, out0);
        draw_cam(T_ItoC1, intr1, out1);
    };

    Eigen::Matrix<double, 17, 1> init_state = Eigen::Matrix<double, 17, 1>::Zero();
    init_state(0, 0) = 0.0;
    init_state.block<4, 1>(1, 0) = rot_2_quat(R_GtoI_init);
    init_state.block<3, 1>(11, 0) = params.init_bg_prior;
    init_state.block<3, 1>(14, 0) = params.init_ba_prior;
    sys.initialize_with_gt(init_state);

    const double dt_imu = 0.005;
    const double dt_cam = 0.064;
    double next_cam_t = dt_cam;

    uint32_t rng = 7654321u;
    auto randn_approx = [&]() -> double {
        double s = 0.0;
        for (int k = 0; k < 6; ++k) {
            rng = 1664525u * rng + 1013904223u;
            s += (rng >> 8) * (1.0 / 16777216.0);
        }
        return (s - 3.0) * 1.41421356;
    };

    Eigen::Matrix3d true_R_GtoI = R_GtoI_init;
    Eigen::Vector3d true_pos = Eigen::Vector3d::Zero();
    hist.push_back({0.0, true_R_GtoI, true_pos});

    Eigen::Vector3d prev_est_p = Eigen::Vector3d::Zero();
    double max_yaw_drift_m = 0.0;
    double max_pitch_drift_m = 0.0;
    double max_step_cm = 0.0;
    double max_rot_speed = 0.0;

    for (int step = 1; step <= 3200; ++step) {
        const double t_imu = step * dt_imu; // 16.0s total
        Eigen::Vector3d w_G = Eigen::Vector3d::Zero();
        if (t_imu > 1.5 && t_imu <= 7.5) {
            // Pure Left/Right Yaw sweeps (+/- 50 deg, peak ~92 deg/s, zero-onset smooth ramp)
            double tau = t_imu - 1.5;
            double env = std::min(1.0, tau / 0.35) * std::min(1.0, (6.0 - tau) / 0.35);
            w_G.z() = env * 0.88 * 1.85 * std::cos(1.85 * tau);
        } else if (t_imu > 8.5 && t_imu <= 14.0) {
            // Pure Up/Down Pitch sweeps (+/- 38 deg, peak ~75 deg/s, zero-onset smooth ramp)
            double tau = t_imu - 8.5;
            double env = std::min(1.0, tau / 0.35) * std::min(1.0, (5.5 - tau) / 0.35);
            w_G.x() = env * 0.66 * 1.98 * std::cos(1.98 * tau);
        }

        Eigen::Vector3d wm_true = true_R_GtoI * w_G;
        if (wm_true.norm() > 1e-8) {
            true_R_GtoI = exp_so3(-wm_true * dt_imu) * true_R_GtoI;
        }
        hist.push_back({t_imu, true_R_GtoI, true_pos});

        Eigen::Vector3d wm_meas = wm_true + params.init_bg_prior + Eigen::Vector3d(randn_approx(), randn_approx(), randn_approx()) * 0.003;
        Eigen::Vector3d am_meas = true_R_GtoI * Eigen::Vector3d(0.0, 0.0, 9.81)
                                + params.init_ba_prior
                                + Eigen::Vector3d(randn_approx(), randn_approx(), randn_approx()) * 0.035;
        sys.feed_measurement_imu(t_imu, wm_meas, am_meas);

        const double cur_dt_off = sys.get_state()->_calib_dt_CAMtoIMU->value()(0);
        if (t_imu >= next_cam_t + std::max(cur_dt_off, 0.0) + 0.010) {
            const double tc = next_cam_t;
            cv::Mat img0, img1;
            render_rs_stereo(tc, img0, img1);
            sys.feed_measurement_stereo(tc, img0, img1, 0, 1);

            Eigen::Vector3d est_p = sys.get_state()->_imu->pos();
            double step_cm = (est_p - prev_est_p).norm() * 100.0;
            prev_est_p = est_p;
            max_step_cm = std::max(max_step_cm, step_cm);
            max_rot_speed = std::max(max_rot_speed, sys.get_state()->_imu->vel().norm());
            if (tc > 1.5 && tc <= 8.5) max_yaw_drift_m = std::max(max_yaw_drift_m, est_p.norm());
            if (tc > 8.5) max_pitch_drift_m = std::max(max_pitch_drift_m, est_p.norm());
            if (static_cast<int>(std::lround(tc / dt_cam)) % 15 == 0) {
                Eigen::Matrix3d Rb;
                Eigen::Vector3d rpy;
                extract_cam_rig_pose_and_rpy(sys.get_state(), true, Rb, rpy);
                Eigen::Vector3d ev = sys.get_state()->_imu->vel();
                std::printf("  [RotTest t=%4.2fs] RPY=(%+5.1f,%+5.1f,%+5.1f) | Pos=(%+6.3f,%+6.3f,%+6.3f) | Vel=(%+5.2f,%+5.2f,%+5.2f) | dt=%+6.2fms | SLAM=%2zu MSCKF=%2zu | step=%.1fcm\n",
                            tc, rpy.x(), rpy.y(), rpy.z(), est_p.x(), est_p.y(), est_p.z(), ev.x(), ev.y(), ev.z(),
                            sys.get_state()->_calib_dt_CAMtoIMU->value()(0) * 1000.0,
                            sys.get_state()->_features_SLAM.size(), sys.get_good_features_MSCKF().size(), step_cm);
            }
            next_cam_t += dt_cam;
        }
    }

    const double est_dt_ms = sys.get_state()->_calib_dt_CAMtoIMU->value()(0) * 1000.0;
    const double final_drift_m = sys.get_state()->_imu->pos().norm();
    std::printf("[RotTest] Converged calib_dt   = %+.2f ms (initial %+.2f ms -> true %+.2f ms)\n",
                est_dt_ms, params.calib_camimu_dt * 1000.0, true_uvc_dt * 1000.0);
    std::printf("[RotTest] Max Pure-Yaw Drift   = %.4f m   | Max Pure-Pitch Drift = %.4f m\n", max_yaw_drift_m, max_pitch_drift_m);
    std::printf("[RotTest] Max Single-Step Jump = %.2f cm  | Peak Spurious |Vel|  = %.3f m/s\n", max_step_cm, max_rot_speed);
    std::printf("[RotTest] Final Pos Drift      = %.4f m   | Final SLAM Landmarks = %zu\n",
                final_drift_m, sys.get_state()->_features_SLAM.size());

    const bool ok = (max_yaw_drift_m < 0.12) &&
                    (max_pitch_drift_m < 0.12) &&
                    (max_step_cm < 6.0) &&
                    (final_drift_m < 0.10);
    std::printf("[RotTest] OVERALL RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int run_record_replay_self_test(const std::string& out_base_dir) {
    std::printf("======================================================================\n");
    std::printf("[RecReplayTest] Verifying Asynchronous Stereo+IMU Recording & Replay\n");
    std::printf("======================================================================\n");

    VioManagerOptions params = make_live_custom_params(true, 640, 480);
    std::string test_root = out_base_dir + "/rec_selftest_tmp";
    std::error_code ec;
    std::filesystem::remove_all(test_root, ec);

    ov_recorder::LiveDatasetRecorder recorder;
    if (!recorder.start(test_root, "", "selftest", true, 640, 480, 1, "COM5", 115200)) {
        std::cerr << "[RecReplayTest] Failed to start recorder!\n";
        return 1;
    }

    auto get_T_ItoC = [&](size_t cid) {
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        T.block<3, 3>(0, 0) = quat_2_Rot(params.camera_extrinsics.at(cid).block<4, 1>(0, 0));
        T.block<3, 1>(0, 3) = params.camera_extrinsics.at(cid).block<3, 1>(4, 0);
        return T;
    };
    const Eigen::Matrix4d T_ItoC0 = get_T_ItoC(0);
    const Eigen::Matrix4d T_ItoC1 = get_T_ItoC(1);
    const Eigen::VectorXd intr0 = params.camera_intrinsics.at(0);
    const Eigen::VectorXd intr1 = params.camera_intrinsics.at(1);

    Eigen::Matrix3d R_GtoC0_init;
    R_GtoC0_init << 1.0,  0.0,  0.0,
                    0.0,  0.0, -1.0,
                    0.0,  1.0,  0.0;
    Eigen::Matrix3d R_GtoI_init = T_ItoC0.block<3, 3>(0, 0).transpose() * R_GtoC0_init;

    std::vector<Eigen::Vector3d> world_pts;
    for (int iy = -6; iy <= 6; ++iy) {
        for (int ix = -9; ix <= 9; ++ix) {
            world_pts.emplace_back(ix * 0.06, 1.25 + 0.15 * std::sin(ix * 0.7 + iy * 0.5), iy * 0.05);
        }
    }
    auto draw_cam = [&](const Eigen::Matrix4d& T_ItoC, const Eigen::VectorXd& intr, const Eigen::Vector3d& p_IinG, cv::Mat& img) {
        img = cv::Mat(480, 640, CV_8UC1, cv::Scalar(180));
        Eigen::Matrix3d R_ItoC = T_ItoC.block<3, 3>(0, 0);
        Eigen::Vector3d p_IinC = T_ItoC.block<3, 1>(0, 3);
        Eigen::Matrix3d R_GtoC = R_ItoC * R_GtoI_init;
        for (size_t k = 0; k < world_pts.size(); ++k) {
            Eigen::Vector3d p_CinC = R_GtoC * (world_pts[k] - p_IinG) + p_IinC;
            if (p_CinC.z() <= 0.2) continue;
            int iu = static_cast<int>(std::lround(intr(0) * (p_CinC.x() / p_CinC.z()) + intr(2)));
            int iv = static_cast<int>(std::lround(intr(1) * (p_CinC.y() / p_CinC.z()) + intr(3)));
            if (iu >= 12 && iu < 628 && iv >= 12 && iv < 468) {
                int r_outer = 5 + static_cast<int>(k % 5);
                int shade = (k % 2 == 0) ? 30 : 240;
                cv::circle(img, cv::Point(iu, iv), r_outer + 3, cv::Scalar(120 + static_cast<int>((k * 37) % 60)), cv::FILLED);
                cv::rectangle(img, cv::Point(iu - r_outer, iv - r_outer), cv::Point(iu + r_outer, iv + r_outer), cv::Scalar(shade), cv::FILLED);
                cv::circle(img, cv::Point(iu + ((k % 3) - 1), iv), 2, cv::Scalar(255 - shade), cv::FILLED);
            }
        }
    };

    const double dt_imu = 0.005;
    const double dt_cam = 0.064;
    double next_cam_t = dt_cam;
    for (int step = 1; step <= 600; ++step) {
        double t_imu = step * dt_imu;
        Eigen::Vector3d wm = params.init_bg_prior;
        Eigen::Vector3d am = R_GtoI_init * Eigen::Vector3d(0.0, 0.0, 9.81) + params.init_ba_prior;
        recorder.push_imu(t_imu, wm, am);
        if (t_imu >= next_cam_t + params.calib_camimu_dt + 0.006) {
            cv::Mat img0, img1;
            draw_cam(T_ItoC0, intr0, Eigen::Vector3d::Zero(), img0);
            draw_cam(T_ItoC1, intr1, Eigen::Vector3d::Zero(), img1);
            recorder.push_frame(next_cam_t, img0, img1);
            next_cam_t += dt_cam;
        }
    }
    recorder.stop();

    std::string discovered_mav0 = ov_recorder::find_latest_recorded_mav0(test_root);
    if (discovered_mav0.empty()) {
        std::cerr << "[RecReplayTest] Failed to auto-discover latest recorded mav0!\n";
        return 1;
    }
    ov_recorder::RecordedDatasetMeta meta = ov_recorder::inspect_recorded_mav0(discovered_mav0);
    auto cam0_list = load_euroc_cam_csv(discovered_mav0 + "/cam0/data.csv");
    auto cam1_list = load_euroc_cam_csv(discovered_mav0 + "/cam1/data.csv");
    auto imu_list  = load_euroc_imu_csv(discovered_mav0 + "/imu0/data.csv");

    VioManagerOptions rep_params = make_live_custom_params(meta.is_stereo, meta.image_width, meta.image_height,
                                                           meta.stereo_calib_path, meta.cam_imu_calib_path);
    VioManager sys(rep_params);
    size_t imu_idx = 0;
    int init_frame = -1;
    int zupt_cnt = 0;
    for (size_t i = 0; i < cam0_list.size(); ++i) {
        double t_cam = cam0_list[i].first;
        cv::Mat img0 = cv::imread(discovered_mav0 + "/cam0/data/" + cam0_list[i].second, cv::IMREAD_GRAYSCALE);
        cv::Mat img1 = cv::imread(discovered_mav0 + "/cam1/data/" + cam1_list[i].second, cv::IMREAD_GRAYSCALE);
        while (imu_idx < imu_list.size() && imu_list[imu_idx].ts_sec <= t_cam + 0.006) {
            sys.feed_measurement_imu(imu_list[imu_idx].ts_sec, imu_list[imu_idx].wm, imu_list[imu_idx].am);
            imu_idx++;
        }
        sys.feed_measurement_stereo(t_cam, img0, img1, 0, 1);
        if (sys.initialized() && init_frame < 0) init_frame = static_cast<int>(i + 1);
        if (sys.initialized() && sys.is_zupt_active()) zupt_cnt++;
    }
    const int final_slam = static_cast<int>(sys.get_state()->_features_SLAM.size());
    const double final_pos_err = sys.get_state()->_imu->pos().norm();
    std::filesystem::remove_all(test_root, ec);

    std::printf("[RecReplayTest] Recorded & Replayed: cam0=%zu, cam1=%zu, imu0=%zu\n",
                cam0_list.size(), cam1_list.size(), imu_list.size());
    std::printf("[RecReplayTest] Replay Cold Init Frame=#%d | Final SLAM=%d | ZUPT=%d | PosDrift=%.5fm\n",
                init_frame, final_slam, zupt_cnt, final_pos_err);
    const bool ok = (cam0_list.size() >= 40) && (cam1_list.size() == cam0_list.size()) &&
                    (imu_list.size() >= 550) && (init_frame > 0 && init_frame <= 14) &&
                    (final_slam >= 25) && (zupt_cnt >= 20) && (final_pos_err < 0.01);
    std::printf("[RecReplayTest] OVERALL RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

// ============================================================================
// 5. Main Entry Point
// ============================================================================
int main(int argc, char** argv) {
#ifdef _WIN32
    {
        std::string exe_folder = ".";
        char mod_path[MAX_PATH] = {0};
        DWORD mlen = GetModuleFileNameA(NULL, mod_path, MAX_PATH);
        if (mlen > 0 && mlen < MAX_PATH) {
            std::string mp(mod_path, mlen);
            size_t sl = mp.find_last_of("\\/");
            if (sl != std::string::npos) exe_folder = mp.substr(0, sl);
        }
        const std::vector<std::string> qt_plat_cands = {
            exe_folder + "\\platforms",
            "C:\\msys64\\ucrt64\\share\\qt6\\plugins\\platforms",
            "C:\\msys64\\ucrt64\\lib\\qt6\\plugins\\platforms",
            "C:\\msys64\\ucrt64\\share\\qt5\\plugins\\platforms",
            "C:\\msys64\\ucrt64\\lib\\qt5\\plugins\\platforms"
        };
        for (const auto& cand_dir : qt_plat_cands) {
            std::string qwin_file = cand_dir + "\\qwindows.dll";
            DWORD attr = GetFileAttributesA(qwin_file.c_str());
            if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
                SetEnvironmentVariableA("QT_QPA_PLATFORM_PLUGIN_PATH", cand_dir.c_str());
                size_t psl = cand_dir.find_last_of("\\/");
                if (psl != std::string::npos) {
                    std::string plug_root = cand_dir.substr(0, psl);
                    SetEnvironmentVariableA("QT_PLUGIN_PATH", plug_root.c_str());
                }
                break;
            }
        }
    }
#endif
    std::string mode = "sim";
    std::string euroc_path = "";
    std::string imu_port = "COM5";
    std::string blackbox_out_dir = resolve_default_outputs_dir(argc, argv);
    std::string datasets_root = ov_recorder::resolve_default_datasets_root(argc, argv);
    std::string record_dir = "";
    std::string custom_tag = "";
    std::string save_preview_path = "";
    std::string calib_yaml_path = "";
    bool enable_blackbox = true;
    bool enable_record = false;
    double record_duration_s = 0.0;
    bool replay_realtime = false;
    bool hold_on_finish = false;
    double replay_speed = 1.0;
    int imu_baud = 115200;
    int cam_id = 1;
    bool cam_explicit = false;
    bool mono_explicit = false;
    double init_thresh_override = -1.0;
    bool use_stereo = true;
    bool headless = false;
    bool calib_online = false;
    bool init_from_gt = true;
    int max_frames = 0;
    int live_w = 640, live_h = 480;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--path" && i + 1 < argc) euroc_path = argv[++i];
        else if (a == "--record") enable_record = true;
        else if (a == "--record_dir" && i + 1 < argc) { record_dir = argv[++i]; enable_record = true; }
        else if (a == "--duration" && i + 1 < argc) record_duration_s = std::stod(argv[++i]);
        else if (a == "--realtime") replay_realtime = true;
        else if (a == "--fast") replay_realtime = false;
        else if (a == "--hold_on_finish") hold_on_finish = true;
        else if (a == "--speed" && i + 1 < argc) { replay_speed = std::max(0.05, std::stod(argv[++i])); replay_realtime = true; }
        else if (a == "--imu" && i + 1 < argc) imu_port = argv[++i];
        else if (a == "--baud" && i + 1 < argc) imu_baud = std::stoi(argv[++i]);
        else if (a == "--cam" && i + 1 < argc) { cam_id = std::stoi(argv[++i]); cam_explicit = true; }
        else if (a == "--mono") { use_stereo = false; mono_explicit = true; }
        else if (a == "--stereo") use_stereo = true;
        else if (a == "--headless") headless = true;
        else if (a == "--calib_online") calib_online = true;
        else if (a == "--init_from_gt") init_from_gt = true;
        else if (a == "--cold_init" || a == "--no_gt_init") init_from_gt = false;
        else if (a == "--no_blackbox") enable_blackbox = false;
        else if (a == "--output_dir" && i + 1 < argc) blackbox_out_dir = argv[++i];
        else if (a == "--tag" && i + 1 < argc) custom_tag = argv[++i];
        else if (a == "--save_preview" && i + 1 < argc) save_preview_path = argv[++i];
        else if (a == "--calib" && i + 1 < argc) calib_yaml_path = argv[++i];
        else if (a == "--init_thresh" && i + 1 < argc) init_thresh_override = std::stod(argv[++i]);
        else if (a == "--max_frames" && i + 1 < argc) max_frames = std::stoi(argv[++i]);
        else if (a == "--width" && i + 1 < argc) live_w = std::stoi(argv[++i]);
        else if (a == "--height" && i + 1 < argc) live_h = std::stoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: run_openvins_win [--mode sim|euroc|live|record|replay] [--path <mav0_dir>]\n"
                      << "                        [--cam 1] [--imu COM5] [--baud 115200]\n"
                      << "                        [--record] [--record_dir <dir>] [--duration <sec>]\n"
                      << "                        [--realtime | --fast] [--speed <1.0>]\n"
                      << "                        [--mono | --stereo] [--max_frames N] [--headless]\n"
                      << "                        [--init_from_gt | --cold_init] [--calib_online]\n"
                      << "                        [--save_preview <png>] [--init_thresh <val>]\n"
                      << "                        [--output_dir <dir>] [--tag <run_tag>] [--no_blackbox]\n";
            return 0;
        } else if (!a.empty() && a[0] != '-' && euroc_path.empty()) {
            euroc_path = a;
        }
    }

    cv::setNumThreads(0);

    if (mode == "robustness_test") {
        return run_robustness_self_test();
    }
    if (mode == "rotation_test") {
        return run_rotation_self_test();
    }
    if (mode == "record_replay_test") {
        return run_record_replay_self_test(blackbox_out_dir);
    }

    // ------------------------------------------------------------------------
    // MODE 1: Built-in SE(3) B-Spline Visual-Inertial Simulation
    // ------------------------------------------------------------------------
    if (mode == "sim") {
        // Keep Simulator measurement noise identical to baseline for apple-to-apple benchmarking
        VioManagerOptions sim_params = make_euroc_params(use_stereo, false, calib_online);
        if (init_thresh_override >= 0.0) {
            sim_params.init_imu_thresh = init_thresh_override;
        }
        if (!init_from_gt) {
            // Start from the true stationary origin of udel_gore.txt for realistic cold-start testing
            sim_params.sim_distance_threshold = -1.0;
        }
        // Auto-locate bundled ov_data/sim/udel_gore.txt regardless of current working directory
        std::string exe_dir = ".";
        if (argc > 0 && argv[0] != nullptr) {
            std::string a0(argv[0]);
            size_t pos = a0.find_last_of("/\\");
            if (pos != std::string::npos) exe_dir = a0.substr(0, pos);
        }
        std::vector<std::string> sim_cands = {
            sim_params.sim_traj_path,
            "ov_data/sim/udel_gore.txt",
            exe_dir + "/../../ov_data/sim/udel_gore.txt",
            exe_dir + "/../ov_data/sim/udel_gore.txt"
        };
        for (const auto& c : sim_cands) {
            std::ifstream tf(c);
            if (tf.is_open()) {
                sim_params.sim_traj_path = c;
                break;
            }
        }
        VioManagerOptions sys_params = sim_params;
        // Adapt ZUPT visual disparity gate to TrackSIM's i.i.d. 1.0-px Gaussian feature noise (Rayleigh(sqrt(2)))
        sys_params.zupt_options.max_median_disparity_px = 2.10;
        sys_params.zupt_options.max_p75_disparity_px = 2.85;
        sys_params.zupt_options.max_gyro_mean_rad_s = 0.025;

        Simulator sim(sim_params);
        VioManager sys(sys_params);
        OpenVinsDashboard gui;
        std::string bb_tag = custom_tag.empty() ? (use_stereo ? "sim_stereo_imu" : "sim_mono_imu") : custom_tag;
        std::unique_ptr<ov_blackbox::OpenVinsBlackboxLogger> blackbox;
        if (enable_blackbox) {
            blackbox = std::make_unique<ov_blackbox::OpenVinsBlackboxLogger>(blackbox_out_dir, bb_tag, "udel_gore_sim");
        }

        Eigen::Matrix<double, 17, 1> init_imustate;
        if (init_from_gt && sim.get_state(sim.current_timestamp(), init_imustate)) {
            init_imustate(0, 0) -= sim.get_true_paramters().calib_camimu_dt;
            sys.initialize_with_gt(init_imustate);
        }

        double buffer_timecam = -1.0;
        std::vector<int> buffer_camids;
        std::vector<std::vector<std::pair<size_t, Eigen::VectorXf>>> buffer_feats;
        Eigen::Vector3d last_wm = Eigen::Vector3d::Zero();
        Eigen::Vector3d last_am(0.0, 0.0, 9.81);

        int frame_cnt = 0;
        int imu_since_cam = 0;
        double err_sq_sum = 0.0;
        int err_cnt = 0;
        Eigen::Matrix3d R_gt_to_est_yaw = Eigen::Matrix3d::Identity();
        Eigen::Vector3d gt_p0 = Eigen::Vector3d::Zero();
        Eigen::Vector3d est_p0 = Eigen::Vector3d::Zero();
        bool has_offset = false;

        std::printf("[OpenVINS-Win] Running B-spline Simulation (%s | %s)...\n",
                    use_stereo ? "Stereo+IMU" : "Mono+IMU",
                    init_from_gt ? "GT-Init" : "Cold-Init");
        while (sim.ok()) {
            double t_imu = 0.0;
            Eigen::Vector3d wm, am;
            if (sim.get_next_imu(t_imu, wm, am)) {
                sys.feed_measurement_imu(t_imu, wm, am);
                last_wm = wm;
                last_am = am;
                imu_since_cam++;
            }

            double t_cam = 0.0;
            std::vector<int> camids;
            std::vector<std::vector<std::pair<size_t, Eigen::VectorXf>>> feats;
            if (sim.get_next_cam(t_cam, camids, feats)) {
                if (buffer_timecam >= 0.0) {
                    auto t0 = std::chrono::steady_clock::now();
                    sys.feed_measurement_simulation(buffer_timecam, buffer_camids, buffer_feats);
                    double proc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    frame_cnt++;

                    Eigen::Matrix<double, 17, 1> gt_imustate = Eigen::Matrix<double, 17, 1>::Zero();
                    bool has_gt = sim.get_state(buffer_timecam + sim_params.calib_camimu_dt, gt_imustate);
                    if (blackbox) {
                        blackbox->log_frame(frame_cnt, buffer_timecam, sys, proc_ms, imu_since_cam, last_am, last_wm, has_gt, gt_imustate);
                    }
                    Eigen::Vector3d gt_p = gt_imustate.block(5, 0, 3, 1);
                    Eigen::Vector3d gt_p_vis = gt_p;
                    if (sys.initialized() && has_gt) {
                        if (!has_offset) {
                            Eigen::Matrix3d R_GtoI_gt = quat_2_Rot(gt_imustate.block(1, 0, 4, 1));
                            Eigen::Matrix3d M = sys.get_state()->_imu->Rot().transpose() * R_GtoI_gt;
                            double dyaw = std::atan2(M(1, 0) - M(0, 1), M(0, 0) + M(1, 1));
                            double cy = std::cos(dyaw), sy = std::sin(dyaw);
                            R_gt_to_est_yaw << cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0;
                            gt_p0 = gt_p;
                            est_p0 = sys.get_state()->_imu->pos();
                            has_offset = true;
                        }
                        gt_p_vis = R_gt_to_est_yaw * (gt_p - gt_p0) + est_p0;
                        double e = (sys.get_state()->_imu->pos() - gt_p_vis).norm();
                        err_sq_sum += e * e;
                        err_cnt++;
                    }

                    if (frame_cnt % 20 == 0 || frame_cnt == 1) {
                        Eigen::Vector3d p = sys.get_state()->_imu->pos();
                        double rmse_cm = (err_cnt > 0) ? std::sqrt(err_sq_sum / err_cnt) * 100.0 : 0.0;
                        std::printf("  Sim Frame [%4d] | Init: %d | Pos: [%+6.2f, %+6.2f, %+6.2f]m | Filter: %.2f ms | ATE RMSE: %.2f cm\n",
                                    frame_cnt, sys.initialized() ? 1 : 0, p.x(), p.y(), p.z(), proc_ms, rmse_cm);
                    }
                    if (!headless) {
                        double fps = 1000.0 / std::max(0.5, proc_ms);
                        if (!gui.render(sys, use_stereo ? "SIM Stereo+IMU" : "SIM Mono+IMU",
                                        frame_cnt, proc_ms, fps, imu_since_cam, (has_gt && has_offset) ? &gt_p_vis : nullptr))
                            break;
                    }
                    imu_since_cam = 0;
                    if (max_frames > 0 && frame_cnt >= max_frames) break;
                }
                buffer_timecam = t_cam;
                buffer_camids = std::move(camids);
                buffer_feats = std::move(feats);
            }
        }
        double final_rmse_cm = (err_cnt > 0) ? std::sqrt(err_sq_sum / err_cnt) * 100.0 : 0.0;
        std::printf("[OpenVINS-Win] Simulation finished: %d frames, ATE RMSE = %.2f cm\n", frame_cnt, final_rmse_cm);
        return 0;
    }

    // ------------------------------------------------------------------------
    // MODE 2: EuRoC MAV Dataset & Recorded Hardware Dataset Replay (euroc / replay)
    // ------------------------------------------------------------------------
    if (mode == "euroc" || mode == "replay") {
        if (mode == "replay") {
            if (euroc_path.empty()) {
                euroc_path = ov_recorder::find_latest_recorded_mav0(datasets_root);
                if (euroc_path.empty()) {
                    std::cerr << "[ERROR] No recorded dataset found under " << datasets_root
                              << ". Please run .\\run_record_demo.bat first or pass --path <mav0_dir>!\n";
                    return 1;
                }
                std::printf("[OpenVINS-Replay] Auto-selected latest recording: %s\n", euroc_path.c_str());
            } else {
                std::string resolved = ov_recorder::resolve_mav0_dir(euroc_path);
                if (!resolved.empty()) euroc_path = resolved;
            }
        } else {
            if (euroc_path.empty()) {
                std::cerr << "[ERROR] Please provide --path <path_to_mav0>\n";
                return 1;
            }
            std::string resolved = ov_recorder::resolve_mav0_dir(euroc_path);
            if (!resolved.empty()) euroc_path = resolved;
        }

        ov_recorder::RecordedDatasetMeta rec_meta = ov_recorder::inspect_recorded_mav0(euroc_path);
        const bool has_euroc_vicon_gt = std::ifstream(euroc_path + "/state_groundtruth_estimate0/data.csv").good();
        const bool is_custom_rig_replay = rec_meta.valid || (mode == "replay" && !has_euroc_vicon_gt);
        if (is_custom_rig_replay) {
            init_from_gt = false;
            if (!mono_explicit && !rec_meta.is_stereo) use_stereo = false;
            if (rec_meta.image_width > 0) live_w = rec_meta.image_width;
            if (rec_meta.image_height > 0) live_h = rec_meta.image_height;
        }

        auto cam0_list = load_euroc_cam_csv(euroc_path + "/cam0/data.csv");
        auto cam1_list = load_euroc_cam_csv(euroc_path + "/cam1/data.csv");
        auto imu_list  = load_euroc_imu_csv(euroc_path + "/imu0/data.csv");
        if (cam0_list.empty() || imu_list.empty()) {
            std::cerr << "[ERROR] Failed to read cam0/imu0 CSVs under: " << euroc_path << "\n";
            return 1;
        }

        std::map<double, Eigen::Matrix<double, 17, 1>> gt_states;
        std::string gt_csv = euroc_path + "/state_groundtruth_estimate0/data.csv";
        std::ifstream f_gt(gt_csv);
        if (f_gt.is_open()) {
            f_gt.close();
            DatasetReader::load_gt_file(gt_csv, gt_states);
        }

        std::map<int64_t, std::string> cam1_by_ns;
        for (const auto& kv : cam1_list) {
            int64_t k_ns = static_cast<int64_t>( std::llround(kv.first * 1e9) );
            cam1_by_ns[k_ns] = kv.second;
        }

        VioManagerOptions params = is_custom_rig_replay
            ? make_live_custom_params(
                  use_stereo, live_w, live_h,
                  calib_yaml_path.empty() ? rec_meta.stereo_calib_path : calib_yaml_path,
                  rec_meta.cam_imu_calib_path)
            : make_euroc_params(use_stereo, true, calib_online);
        if (init_thresh_override >= 0.0) {
            params.init_imu_thresh = init_thresh_override;
        }
        VioManager sys(params);
        OpenVinsDashboard gui;
        std::string default_tag = is_custom_rig_replay
            ? (use_stereo ? "replay_stereo_imu" : "replay_mono_imu")
            : (use_stereo ? "euroc_stereo_imu" : "euroc_mono_imu");
        std::string bb_tag = custom_tag.empty() ? default_tag : custom_tag;
        std::unique_ptr<ov_blackbox::OpenVinsBlackboxLogger> blackbox;
        if (enable_blackbox) {
            blackbox = std::make_unique<ov_blackbox::OpenVinsBlackboxLogger>(blackbox_out_dir, bb_tag, euroc_path);
        }

        std::printf("[OpenVINS-Win] Loaded %s: cam0=%zu, cam1=%zu, imu0=%zu, gt=%zu (%s | %s%s)\n",
                    is_custom_rig_replay ? "Recorded Hardware Dataset" : "EuRoC",
                    cam0_list.size(), cam1_list.size(), imu_list.size(), gt_states.size(),
                    use_stereo ? "Stereo+IMU" : "Mono+IMU",
                    init_from_gt ? "GT-Init" : "Cold-Init",
                    replay_realtime ? ", RealTime-Paced" : ", MaxSpeed");

        // P5: Locate first on-disk camera frame first and skip orphan pre-clip IMU samples
        auto file_exists_fast = [](const std::string& p) -> bool {
            std::ifstream fs(p, std::ios::binary);
            return fs.good();
        };
        size_t first_valid_cam_i = 0;
        bool found_valid_cam = false;
        for (size_t i = 0; i < cam0_list.size(); ++i) {
            if (!file_exists_fast(euroc_path + "/cam0/data/" + cam0_list[i].second)) continue;
            if (use_stereo) {
                int64_t k_ns = static_cast<int64_t>(std::llround(cam0_list[i].first * 1e9));
                auto it1 = cam1_by_ns.lower_bound(k_ns - 2000000);
                if (it1 == cam1_by_ns.end() || std::llabs(it1->first - k_ns) > 5000000) continue;
                if (!file_exists_fast(euroc_path + "/cam1/data/" + it1->second)) continue;
            }
            first_valid_cam_i = i;
            found_valid_cam = true;
            break;
        }

        size_t imu_idx = 0;
        if (found_valid_cam) {
            // In cold-init mode, start IMU & camera streams simultaneously at t_cam0 to measure real cold-start convergence time
            double pre_imu_lead = init_from_gt ? (params.init_window_time + 0.10) : 0.05;
            double min_imu_ts = cam0_list[first_valid_cam_i].first - pre_imu_lead;
            while (imu_idx < imu_list.size() && imu_list[imu_idx].ts_sec < min_imu_ts) {
                imu_idx++;
            }
            if (first_valid_cam_i > 0 || imu_idx > 0) {
                std::printf("[OpenVINS-Win] Skipped %zu missing camera entries & %zu orphan pre-clip IMU samples before t=%.3f s\n",
                            first_valid_cam_i, imu_idx, cam0_list[first_valid_cam_i].first);
            }
        }

        int frame_cnt = 0;
        double err_sq_sum = 0.0;
        int err_cnt = 0;
        double proc_ms_sum = 0.0;
        Eigen::Matrix3d R_gt_to_est_yaw = Eigen::Matrix3d::Identity();
        Eigen::Vector3d gt_p0 = Eigen::Vector3d::Zero();
        Eigen::Vector3d est_p0 = Eigen::Vector3d::Zero();
        bool has_offset = false;
        Eigen::Vector3d last_wm = Eigen::Vector3d::Zero();
        Eigen::Vector3d last_am(0.0, 0.0, 9.81);

        const double replay_t0_cam = found_valid_cam ? cam0_list[first_valid_cam_i].first : 0.0;
        const auto replay_wall_t0 = std::chrono::steady_clock::now();

        for (size_t i = first_valid_cam_i; i < cam0_list.size(); ++i) {
            double t_cam = cam0_list[i].first;
            const std::string p_img0 = euroc_path + "/cam0/data/" + cam0_list[i].second;
            if (!file_exists_fast(p_img0)) continue;

            std::string p_img1;
            if (use_stereo) {
                int64_t k_ns = static_cast<int64_t>(std::llround(t_cam * 1e9));
                auto it1 = cam1_by_ns.lower_bound(k_ns - 2000000);
                if (it1 == cam1_by_ns.end() || std::llabs(it1->first - k_ns) > 5000000) continue;
                p_img1 = euroc_path + "/cam1/data/" + it1->second;
                if (!file_exists_fast(p_img1)) continue;
            }

            cv::Mat img0 = cv::imread(p_img0, cv::IMREAD_GRAYSCALE);
            if (img0.empty()) continue;

            cv::Mat img1;
            if (use_stereo) {
                img1 = cv::imread(p_img1, cv::IMREAD_GRAYSCALE);
                if (img1.empty()) continue;
            }

            if (replay_realtime && i > first_valid_cam_i) {
                double target_elapsed = (t_cam - replay_t0_cam) / replay_speed;
                double wall_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - replay_wall_t0).count();
                if (target_elapsed > wall_elapsed + 0.002) {
                    std::this_thread::sleep_for(std::chrono::duration<double>(target_elapsed - wall_elapsed));
                }
            }

            // Feed IMU samples for verified on-disk image frames with +60ms post-init lookahead so positive calib_dt up to +45ms never starves Propagator
            const double cur_dt_off = sys.get_state()->_calib_dt_CAMtoIMU->value()(0);
            const double imu_lookahead = sys.initialized() ? std::max(cur_dt_off + 0.015, 0.060) : (std::max(cur_dt_off, 0.0) + 0.008);
            int imu_fed = 0;
            while (imu_idx < imu_list.size() && imu_list[imu_idx].ts_sec <= t_cam + imu_lookahead) {
                last_wm = imu_list[imu_idx].wm;
                last_am = imu_list[imu_idx].am;
                sys.feed_measurement_imu(imu_list[imu_idx].ts_sec, last_wm, last_am);
                gui.push_imu_sample(last_am, last_wm);
                imu_idx++;
                imu_fed++;
            }

            Eigen::Matrix<double, 17, 1> gt_state = Eigen::Matrix<double, 17, 1>::Zero();
            bool has_gt = get_gt_state_fast(t_cam, gt_state, gt_states);

            auto t0 = std::chrono::steady_clock::now();
            if (!sys.initialized() && init_from_gt && has_gt) {
                sys.initialize_with_gt(gt_state);
                continue;
            }
            if (use_stereo) {
                sys.feed_measurement_stereo(t_cam, img0, img1, 0, 1);
            } else {
                sys.feed_measurement_monocular(t_cam, img0, 0);
            }
            double proc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            proc_ms_sum += proc_ms;
            frame_cnt++;

            if (blackbox) {
                blackbox->log_frame(frame_cnt, t_cam, sys, proc_ms, imu_fed, last_am, last_wm, has_gt, gt_state);
            }

            Eigen::Vector3d gt_p = gt_state.block(5, 0, 3, 1);
            Eigen::Vector3d gt_p_vis = gt_p;
            if (sys.initialized() && has_gt) {
                if (!has_offset) {
                    Eigen::Matrix3d R_GtoI_gt = quat_2_Rot(gt_state.block(1, 0, 4, 1));
                    Eigen::Matrix3d M = sys.get_state()->_imu->Rot().transpose() * R_GtoI_gt;
                    double dyaw = std::atan2(M(1, 0) - M(0, 1), M(0, 0) + M(1, 1));
                    double cy = std::cos(dyaw), sy = std::sin(dyaw);
                    R_gt_to_est_yaw << cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0;
                    gt_p0 = gt_p;
                    est_p0 = sys.get_state()->_imu->pos();
                    has_offset = true;
                }
                gt_p_vis = R_gt_to_est_yaw * (gt_p - gt_p0) + est_p0;
                double e = (sys.get_state()->_imu->pos() - gt_p_vis).norm();
                err_sq_sum += e * e;
                err_cnt++;
            }

            double avg_ms = proc_ms_sum / frame_cnt;
            double fps = 1000.0 / std::max(0.5, proc_ms);
            if (frame_cnt % 20 == 0 || frame_cnt == 1) {
                Eigen::Vector3d p = sys.get_state()->_imu->pos();
                if (is_custom_rig_replay) {
                    Eigen::Matrix3d R_cam_w = Eigen::Matrix3d::Identity();
                    Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
                    extract_cam_rig_pose_and_rpy(sys.get_state(), sys.initialized(), R_cam_w, rpy);
                    std::printf("  Replay [%4d/%4zu] | Init: %d | ZUPT: %d | SLAM: %2zu | Pos: [%+6.3f, %+6.3f, %+6.3f]m | RPY: (%+5.1f, %+5.1f, %+5.1f) | VIO: %.2f ms\n",
                                frame_cnt, cam0_list.size(), sys.initialized() ? 1 : 0, sys.is_zupt_active() ? 1 : 0,
                                sys.get_state()->_features_SLAM.size(), p.x(), p.y(), p.z(), rpy.x(), rpy.y(), rpy.z(), proc_ms);
                } else {
                    double rmse_cm = (err_cnt > 0) ? std::sqrt(err_sq_sum / err_cnt) * 100.0 : 0.0;
                    std::printf("  EuRoC [%4d] | Init: %d | Pos: [%+6.2f, %+6.2f, %+6.2f]m | %.2f ms (Avg %.2f ms, %.1f FPS) | ATE RMSE: %.2f cm\n",
                                frame_cnt, sys.initialized() ? 1 : 0, p.x(), p.y(), p.z(), proc_ms, avg_ms, 1000.0 / std::max(0.5, avg_ms), rmse_cm);
                }
            }

            if (!headless) {
                const std::string gui_label = is_custom_rig_replay
                    ? (use_stereo ? "REPLAY Stereo+IMU" : "REPLAY Mono+IMU")
                    : (use_stereo ? "EuRoC Stereo+IMU" : "EuRoC Mono+IMU");
                if (!gui.render(sys, gui_label,
                                frame_cnt, proc_ms, fps, imu_fed, (has_gt && has_offset) ? &gt_p_vis : nullptr))
                    break;
            }
            if (max_frames > 0 && frame_cnt >= max_frames) break;
        }

        double avg_ms = (frame_cnt > 0) ? (proc_ms_sum / frame_cnt) : 0.0;
        if (is_custom_rig_replay) {
            Eigen::Vector3d fp = sys.get_state()->_imu->pos();
            std::printf("[OpenVINS-Replay] Complete: %d frames | Avg %.2f ms/frame (%.1f compute FPS) | Final Pos: [%+.3f, %+.3f, %+.3f]m\n",
                        frame_cnt, avg_ms, (avg_ms > 0.0 ? 1000.0 / avg_ms : 0.0), fp.x(), fp.y(), fp.z());
        } else {
            double final_rmse_cm = (err_cnt > 0) ? std::sqrt(err_sq_sum / err_cnt) * 100.0 : 0.0;
            std::printf("[OpenVINS-Win] EuRoC Complete: %d frames | Avg %.2f ms/frame (%.1f FPS) | ATE RMSE = %.2f cm\n",
                        frame_cnt, avg_ms, (avg_ms > 0.0 ? 1000.0 / avg_ms : 0.0), final_rmse_cm);
        }
        if (!headless && hold_on_finish && frame_cnt > 0) {
            std::printf("[OpenVINS-GUI] Playback finished. Drag mouse in 3D view to inspect trajectory, or press 'q'/ESC to exit.\n");
            std::fflush(stdout);
            const std::string done_label = is_custom_rig_replay
                ? "REPLAY FINISHED (Press q/ESC)"
                : "EuRoC OFFICIAL DATASET FINISHED (Press q/ESC)";
            while (gui.render(sys, done_label, frame_cnt, avg_ms, (avg_ms > 0.0 ? 1000.0 / avg_ms : 0.0), 0, nullptr)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        }
        return 0;
    }

    // ------------------------------------------------------------------------
    // MODE 3 & MODE 4: Live Hardware VIO (live) & Dedicated Dataset Recorder (record)
    // ------------------------------------------------------------------------
    if (mode == "live" || mode == "record") {
        bool live_stereo = use_stereo;

        WitMotionImuDriver imu(imu_port, imu_baud);
        bool imu_ok = imu.start();
        if (imu_ok) {
            std::printf("[OpenVINS-Win] Connected WitMotion IMU on %s @ %d baud.\n",
                        imu.port().c_str(), imu.baud());
            std::fflush(stdout);
        }

        {
            auto backends = cv::videoio_registry::getCameraBackends();
            std::printf("[OpenVINS-Win] OpenCV camera backends:");
            for (auto b : backends) std::printf(" %s", cv::videoio_registry::getBackendName(b).c_str());
            std::printf("\n");
            std::fflush(stdout);
        }

        auto try_open_cam = [&](int idx, cv::VideoCapture& out_cap, cv::Mat& sample_frame) -> bool {
            cv::VideoCapture c;
            int used_api = cv::CAP_ANY;
#ifdef _WIN32
            bool ok = c.open(idx, cv::CAP_DSHOW);
            if (ok && c.isOpened()) used_api = cv::CAP_DSHOW;
            if (!ok || !c.isOpened()) {
                ok = c.open(idx, cv::CAP_MSMF);
                if (ok && c.isOpened()) used_api = cv::CAP_MSMF;
            }
            if (!ok || !c.isOpened()) {
                ok = c.open(idx);
                used_api = cv::CAP_ANY;
            }
#else
            bool ok = c.open(idx);
#endif
            if (!ok || !c.isOpened()) return false;
            const int mjpg_fcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
            c.set(cv::CAP_PROP_BUFFERSIZE, 1);
            c.set(cv::CAP_PROP_FOURCC, mjpg_fcc);
            c.set(cv::CAP_PROP_FRAME_WIDTH, live_stereo ? live_w * 2 : live_w);
            c.set(cv::CAP_PROP_FRAME_HEIGHT, live_h);
            c.set(cv::CAP_PROP_FOURCC, mjpg_fcc);
            c.set(cv::CAP_PROP_FPS, 30);

            // Restore clean hardware auto-exposure (eliminates dark high-gain shot noise from forced -6 exposure)
#ifdef _WIN32
            const double auto_ae = (used_api == cv::CAP_DSHOW) ? 0.75 : 3.0;
#else
            const double auto_ae = 3.0;
#endif
            c.set(cv::CAP_PROP_AUTO_EXPOSURE, auto_ae);

            cv::Mat f;
            for (int w = 0; w < 6; ++w) c.read(f);
            if (f.empty()) return false;

            cv::Mat f_gray;
            if (f.channels() == 3) cv::cvtColor(f, f_gray, cv::COLOR_BGR2GRAY);
            else if (f.channels() == 4) cv::cvtColor(f, f_gray, cv::COLOR_BGRA2GRAY);
            else f_gray = f;
            double mean_luma = cv::mean(f_gray)[0];

            std::printf("[OpenVINS-Win] Probed Camera #%d (%s): %dx%d | target=30fps (reported %.1f) | exp=hardware_auto | luma=%.1f\n",
                        idx, c.getBackendName().c_str(), f.cols, f.rows, c.get(cv::CAP_PROP_FPS), mean_luma);
            std::fflush(stdout);
            if (live_stereo && f.cols < 2 * f.rows) {
                return false;
            }
            sample_frame = f;
            out_cap = std::move(c);
            return true;
        };

        std::vector<int> cam_cands;
        if (cam_explicit) cam_cands.push_back(cam_id);
        for (int idx : {1, 0, 2, 3, 4, 5}) {
            bool seen = false;
            for (int s : cam_cands) if (s == idx) { seen = true; break; }
            if (!seen) cam_cands.push_back(idx);
        }

        cv::VideoCapture cap;
        cv::Mat first_probe;
        int opened_cam_id = -1;
        for (int idx : cam_cands) {
            if (try_open_cam(idx, cap, first_probe)) {
                opened_cam_id = idx;
                if (cam_explicit && idx != cam_id) {
                    std::printf("[OpenVINS-Win] Note: camera %d is not a side-by-side stereo stream; switched to stereo camera index %d.\n",
                                cam_id, idx);
                }
                break;
            }
        }
        if (!imu_ok) {
            std::cerr << "[ERROR] Could not connect to WitMotion IMU (scanned active OS COM ports @ multiple bauds).\n";
            return 1;
        }
        if (opened_cam_id < 0 || !cap.isOpened()) {
            std::cerr << "[ERROR] Failed to open " << (live_stereo ? "side-by-side stereo" : "USB")
                      << " camera (tried index " << cam_id << " and 0..5).\n";
            return 1;
        }

        AsyncCameraDriver cam_driver(std::move(cap), live_stereo, live_w, live_h, [&imu]() {
            return imu.now_rel_sec();
        });
        cam_driver.start();

        // Synchronize camera & IMU clocks and purge stale serial packets buffered during UVC probing
        {
            CameraFramePacket warmup_pkt;
            if (cam_driver.pop_next(warmup_pkt, 2000)) {
                const size_t purged = imu.discard_older_than(warmup_pkt.timestamp - 0.040);
                std::printf("[OpenVINS-Win] Camera stream synchronized at t=%.3fs (purged %zu stale startup IMU samples).\n",
                            warmup_pkt.timestamp, purged);
                std::fflush(stdout);
            }
        }

        // --------------------------------------------------------------------
        // MODE 4: Dedicated Zero-Overhead Hardware Recorder (--mode record)
        // --------------------------------------------------------------------
        if (mode == "record") {
            std::string target_rec_dir = !record_dir.empty() ? record_dir : euroc_path;
            ov_recorder::LiveDatasetRecorder recorder;
            if (!recorder.start(datasets_root, target_rec_dir, custom_tag, live_stereo, live_w, live_h,
                                opened_cam_id, imu.port(), imu.baud(), calib_yaml_path)) {
                cam_driver.stop();
                imu.stop();
                return 1;
            }

            const char* kRecWin = "OpenVINS Hardware Dataset Recorder";
            if (!headless) {
                cv::namedWindow(kRecWin, cv::WINDOW_NORMAL);
                cv::resizeWindow(kRecWin, 1320, 580);
            }
            std::printf("[Recorder] Capturing Camera #%d (%dx%d %s) + WitMotion IMU (%s @ %d).\n",
                        opened_cam_id, live_w, live_h, live_stereo ? "Stereo" : "Mono", imu.port().c_str(), imu.baud());
            std::printf("[Recorder] Controls: SPACE = Pause/Resume | 'q' or ESC = Finish & Save Dataset.\n");
            std::fflush(stdout);

            std::deque<Eigen::Vector3d> acc_hist, gyro_hist;
            auto wall_t0 = std::chrono::steady_clock::now();
            int rec_loop_frames = 0;
            cv::Mat last_rec_canvas;

            while (true) {
                CameraFramePacket pkt;
                if (!cam_driver.pop_next(pkt, 500)) continue;
                imu.wait_until_ts(pkt.timestamp + 0.006, 12);

                auto imus = imu.pop_all();
                for (const auto& m : imus) {
                    recorder.push_imu(m.timestamp, m.wm, m.am);
                    acc_hist.push_back(m.am);
                    gyro_hist.push_back(m.wm);
                    if (acc_hist.size() > 180) acc_hist.pop_front();
                    if (gyro_hist.size() > 180) gyro_hist.pop_front();
                }
                recorder.push_frame(pkt.timestamp, pkt.img0, pkt.img1);
                rec_loop_frames++;

                const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
                if (rec_loop_frames % 20 == 0 || rec_loop_frames == 1) {
                    std::printf("  [REC %5.1fs] Saved Frames: %4llu (Queue: %d) | Saved IMUs: %5llu | Cam: %4.1fHz | IMU: %5.1fHz%s\n",
                                recorder.recorded_duration_sec(),
                                static_cast<unsigned long long>(recorder.written_frames()),
                                recorder.queued_frames(),
                                static_cast<unsigned long long>(recorder.written_imu()),
                                cam_driver.capture_fps(), imu.imu_rate_hz(),
                                recorder.is_paused() ? " [PAUSED]" : "");
                    std::fflush(stdout);
                }

                if (!headless) {
                    last_rec_canvas = ov_recorder::build_record_studio_canvas(
                        pkt.img0, pkt.img1, live_stereo, acc_hist, gyro_hist,
                        recorder, cam_driver.capture_fps(), imu.imu_rate_hz(), wall_s);
                    cv::imshow(kRecWin, last_rec_canvas);
                    int key = cv::waitKey(1) & 0xFF;
                    if (key == ' ') recorder.set_paused(!recorder.is_paused());
                    if (key == 'q' || key == 'Q' || key == 27) break;
                }
                if (max_frames > 0 && static_cast<int>(recorder.written_frames()) >= max_frames) break;
                if (record_duration_s > 0.0 && recorder.recorded_duration_sec() >= record_duration_s) break;
            }

            cam_driver.stop();
            imu.stop();
            recorder.stop();
            if (!save_preview_path.empty() && !last_rec_canvas.empty()) {
                cv::imwrite(save_preview_path, last_rec_canvas);
            }
            return 0;
        }

        // --------------------------------------------------------------------
        // MODE 3: Live Hardware OpenVINS VIO (with optional --record background recording)
        // --------------------------------------------------------------------
        VioManagerOptions params = make_live_custom_params(live_stereo, live_w, live_h, calib_yaml_path);
        if (init_thresh_override >= 0.0) {
            params.init_imu_thresh = init_thresh_override;
        }
        VioManager sys(params);
        OpenVinsDashboard gui;
        std::string bb_tag = custom_tag.empty() ? (live_stereo ? "live_stereo_imu" : "live_mono_imu") : custom_tag;
        std::unique_ptr<ov_blackbox::OpenVinsBlackboxLogger> blackbox;
        if (enable_blackbox) {
            blackbox = std::make_unique<ov_blackbox::OpenVinsBlackboxLogger>(blackbox_out_dir, bb_tag, "live_usb_witmotion");
        }

        std::unique_ptr<ov_recorder::LiveDatasetRecorder> bg_recorder;
        if (enable_record) {
            bg_recorder = std::make_unique<ov_recorder::LiveDatasetRecorder>();
            if (!bg_recorder->start(datasets_root, record_dir, custom_tag, live_stereo, live_w, live_h,
                                    opened_cam_id, imu.port(), imu.baud(), calib_yaml_path)) {
                bg_recorder.reset();
            }
        }

        std::printf("[OpenVINS-Win] Live Camera #%d started (raw %dx%d -> per-eye %dx%d, %s%s).\n",
                    opened_cam_id, first_probe.cols, first_probe.rows, live_w, live_h,
                    live_stereo ? "Stereo+IMU" : "Mono+IMU",
                    bg_recorder ? ", +Recording" : "");
        std::printf("[OpenVINS-Win] VIO active: hold steady ~0.65s for instant stereo init (or move smoothly)! Press 'q' to quit.\n");
        std::fflush(stdout);

        int frame_cnt = 0;
        auto t_fps = std::chrono::steady_clock::now();
        auto live_wall_t0 = t_fps;
        double smooth_fps = 15.0;
        Eigen::Vector3d last_wm = Eigen::Vector3d::Zero();
        Eigen::Vector3d last_am(0.0, 0.0, 9.81);
        Eigen::Matrix<double, 17, 1> dummy_gt = Eigen::Matrix<double, 17, 1>::Zero();
        cv::Mat last_canvas;

        while (true) {
            CameraFramePacket pkt;
            if (!cam_driver.pop_next(pkt, 500)) continue;
            const double t_cam = pkt.timestamp;

            const double cur_dt = sys.get_state()->_calib_dt_CAMtoIMU->value()(0);
            imu.wait_until_ts(t_cam + cur_dt + 0.006, 12);

            auto imus = imu.pop_all();
            for (const auto& m : imus) {
                last_wm = m.wm;
                last_am = m.am;
                if (bg_recorder) bg_recorder->push_imu(m.timestamp, m.wm, m.am);
                sys.feed_measurement_imu(m.timestamp, m.wm, m.am);
                gui.push_imu_sample(m.am, m.wm);
            }
            if (bg_recorder) {
                bg_recorder->push_frame(t_cam, pkt.img0, pkt.img1);
            }

            auto t0 = std::chrono::steady_clock::now();
            if (live_stereo && !pkt.img1.empty()) {
                sys.feed_measurement_stereo(t_cam, pkt.img0, pkt.img1, 0, 1);
            } else {
                sys.feed_measurement_monocular(t_cam, pkt.img0, 0);
            }
            double proc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            auto now = std::chrono::steady_clock::now();
            double dt_wall = std::chrono::duration<double>(now - t_fps).count();
            t_fps = now;
            if (dt_wall > 1e-4) smooth_fps = 0.88 * smooth_fps + 0.12 * (1.0 / dt_wall);
            frame_cnt++;

            if (blackbox) {
                blackbox->log_frame(frame_cnt, t_cam, sys, proc_ms, static_cast<int>(imus.size()), last_am, last_wm, false, dummy_gt);
            }

            if (frame_cnt % 20 == 0 || frame_cnt == 1) {
                Eigen::Vector3d p = sys.get_state()->_imu->pos();
                Eigen::Matrix3d R_cam_w = Eigen::Matrix3d::Identity();
                Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
                extract_cam_rig_pose_and_rpy(sys.get_state(), sys.initialized(), R_cam_w, rpy);
                std::printf("  Live [%4d] | Init: %d | Cam: %4.1fHz | IMU: %5.1fHz (%2zu/f) | SLAM: %2zu | Pos: [%+6.3f, %+6.3f, %+6.3f]m | CamRPY: (%+5.1f, %+5.1f, %+5.1f) | VIO: %.2f ms\n",
                            frame_cnt, sys.initialized() ? 1 : 0,
                            cam_driver.capture_fps(), imu.imu_rate_hz(), imus.size(),
                            sys.get_state()->_features_SLAM.size(),
                            p.x(), p.y(), p.z(), rpy.x(), rpy.y(), rpy.z(), proc_ms);
                std::fflush(stdout);
            }

            if (!headless) {
                const std::string live_label = bg_recorder
                    ? (live_stereo ? "LIVE+REC Stereo+IMU" : "LIVE+REC Mono+IMU")
                    : (live_stereo ? "LIVE Stereo+IMU" : "LIVE Mono+IMU");
                if (!gui.render(sys, live_label,
                                frame_cnt, proc_ms, smooth_fps, static_cast<int>(imus.size()), nullptr, &last_canvas))
                    break;
            } else if (!save_preview_path.empty()) {
                last_canvas = gui.build_canvas(sys, live_stereo ? "LIVE Stereo+IMU" : "LIVE Mono+IMU",
                                               frame_cnt, proc_ms, smooth_fps, static_cast<int>(imus.size()), nullptr);
            }
            if (max_frames > 0 && frame_cnt >= max_frames) break;
            if (record_duration_s > 0.0 && std::chrono::duration<double>(now - live_wall_t0).count() >= record_duration_s) break;
        }
        cam_driver.stop();
        imu.stop();
        if (bg_recorder) bg_recorder->stop();
        if (!save_preview_path.empty() && !last_canvas.empty()) {
            cv::imwrite(save_preview_path, last_canvas);
            std::printf("[OpenVINS-Win] Saved preview snapshot -> %s\n", save_preview_path.c_str());
        }
        return 0;
    }

    std::cerr << "[ERROR] Unknown --mode " << mode << " (expected sim, euroc, live, record, or replay)\n";
    return 1;
}
