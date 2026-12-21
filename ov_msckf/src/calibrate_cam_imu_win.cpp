/*
 * Interactive Camera-IMU Spatial & Temporal Extrinsic Calibrator (Windows & Linux)
 * Calibrates R_C0toI, p_C0inI, and calib_camimu_dt (t_imu = t_cam + td) using
 * live Side-by-Side Stereo Camera + 200Hz WitMotion IMU facing a stationary checkerboard.
 *
 * Saves OpenVINS-ready extrinsics directly to config/cam_imu_calib.yaml
 *
 * Usage:
 *   calibrate_cam_imu_win.exe [--cam 1] [--imu COM6] [--baud 115200]
 *                             [--cols 11] [--rows 8] [--square_mm 25]
 *                             [--duration 0] [--self_test]
 */

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <conio.h>
#include <direct.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>
#endif

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/objdetect.hpp>

#include <Eigen/Dense>
#include <Eigen/SVD>

#ifndef M_PI
#define M_PI 3.1415926535897932384626433832795
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double kGravityMag = 9.80665;

bool dir_exists(const std::string& p) {
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(p.c_str());
    return (attr != INVALID_FILE_ATTRIBUTES) && (attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

void ensure_dir(const std::string& p) {
    if (p.empty() || dir_exists(p)) return;
#ifdef _WIN32
    _mkdir(p.c_str());
#else
    mkdir(p.c_str(), 0755);
#endif
}

std::string resolve_project_root() {
    if (dir_exists("OpenVINS-zk-dev/ov_msckf")) return "OpenVINS-zk-dev";
    if (dir_exists("ov_msckf")) return ".";
    if (dir_exists("../../ov_msckf")) return "../..";
    return ".";
}

// ============================================================================
// SO(3) & S^2 Manifold Helpers
// ============================================================================
Eigen::Matrix3d skew_sym(const Eigen::Vector3d& v) {
    Eigen::Matrix3d S;
    S <<     0.0, -v.z(),  v.y(),
          v.z(),     0.0, -v.x(),
         -v.y(),  v.x(),     0.0;
    return S;
}

Eigen::Matrix3d so3_exp(const Eigen::Vector3d& phi) {
    const double theta2 = phi.squaredNorm();
    const double theta = std::sqrt(theta2);
    const Eigen::Matrix3d K = skew_sym(phi);
    if (theta < 1e-8) {
        return Eigen::Matrix3d::Identity() + K + 0.5 * K * K;
    }
    const double s = std::sin(theta) / theta;
    const double c = (1.0 - std::cos(theta)) / theta2;
    return Eigen::Matrix3d::Identity() + s * K + c * (K * K);
}

Eigen::Vector3d so3_log(const Eigen::Matrix3d& R) {
    const double cos_theta = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    const double theta = std::acos(cos_theta);
    Eigen::Vector3d v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    if (theta < 1e-8) {
        return 0.5 * v;
    }
    if (M_PI - theta < 1e-5) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(0.5 * (R + R.transpose()));
        Eigen::Vector3d axis = es.eigenvectors().col(2).normalized();
        if (axis.dot(v) < 0.0) axis = -axis;
        return theta * axis;
    }
    return (0.5 * theta / std::sin(theta)) * v;
}

Eigen::Matrix3d project_so3(const Eigen::Matrix3d& M) {
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
    if ((U * V.transpose()).determinant() < 0.0) S(2, 2) = -1.0;
    return U * S * V.transpose();
}

void s2_tangent_basis(const Eigen::Vector3d& g_unit, Eigen::Vector3d& b1, Eigen::Vector3d& b2) {
    Eigen::Vector3d ref = (std::abs(g_unit.x()) < 0.8) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    b1 = (ref - ref.dot(g_unit) * g_unit).normalized();
    b2 = g_unit.cross(b1).normalized();
}

Eigen::Vector3d s2_boxplus(const Eigen::Vector3d& g_unit, const Eigen::Vector2d& dphi) {
    Eigen::Vector3d b1, b2;
    s2_tangent_basis(g_unit, b1, b2);
    Eigen::Vector3d omega = dphi.x() * b1 + dphi.y() * b2;
    return (so3_exp(omega) * g_unit).normalized();
}

Eigen::Vector3d rot_to_rpy_deg(const Eigen::Matrix3d& R) {
    const double rad2deg = 180.0 / M_PI;
    double roll  = std::atan2(R(2, 1), R(2, 2)) * rad2deg;
    double pitch = std::asin(std::clamp(-R(2, 0), -1.0, 1.0)) * rad2deg;
    double yaw   = std::atan2(R(1, 0), R(0, 0)) * rad2deg;
    return Eigen::Vector3d(roll, pitch, yaw);
}

// ============================================================================
// Hardware Drivers (Exact Match to run_openvins_win.cpp Clock & Framing)
// ============================================================================
struct RawImuSample {
    double timestamp = 0.0;
    Eigen::Vector3d wm = Eigen::Vector3d::Zero();
    Eigen::Vector3d am = Eigen::Vector3d(0.0, 0.0, kGravityMag);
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
        auto open_serial_win = [](const std::string& c, int baud) -> HANDLE {
            std::string dev = "\\\\.\\" + c;
            HANDLE h = CreateFileA(dev.c_str(), GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
            if (h == INVALID_HANDLE_VALUE) return INVALID_HANDLE_VALUE;
            DCB dcb{};
            dcb.DCBlength = sizeof(dcb);
            if (GetCommState(h, &dcb)) {
                dcb.BaudRate = baud;
                dcb.ByteSize = 8;
                dcb.StopBits = ONESTOPBIT;
                dcb.Parity = NOPARITY;
                dcb.fBinary = TRUE;
                SetCommState(h, &dcb);
            }
            COMMTIMEOUTS to = {MAXDWORD, MAXDWORD, 4, 0, 10};
            SetCommTimeouts(h, &to);
            SetupComm(h, 4096, 1024);
            PurgeComm(h, PURGE_RXCLEAR | PURGE_TXCLEAR);
            return h;
        };

        auto has_valid_witmotion = [](HANDLE h, int wait_ms) -> bool {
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
            return false;
        };

        const uint8_t unlock_cmd[5]   = {0xFF, 0xAA, 0x69, 0x88, 0xB5};
        const uint8_t rate200_cmd[5]  = {0xFF, 0xAA, 0x03, 0x0B, 0x00};
        const uint8_t baud115k_cmd[5] = {0xFF, 0xAA, 0x04, 0x06, 0x00};
        const uint8_t save_cmd[5]     = {0xFF, 0xAA, 0x00, 0x00, 0x00};

        std::vector<std::string> raw_cands = {port_, "COM6", "COM5", "COM4", "COM3", "COM7", "COM8"};
        std::vector<std::string> cands;
        for (const auto& c : raw_cands) {
            if (c.empty() || c[0] == '/') continue;
            bool seen = false;
            for (const auto& s : cands) if (s == c) { seen = true; break; }
            if (!seen) cands.push_back(c);
        }

        HANDLE h_good = INVALID_HANDLE_VALUE;
        for (const auto& c : cands) {
            HANDLE h = open_serial_win(c, baud_);
            if (h != INVALID_HANDLE_VALUE) {
                if (has_valid_witmotion(h, 260)) {
                    DWORD nw = 0;
                    WriteFile(h, unlock_cmd, 5, &nw, NULL);
                    Sleep(15);
                    WriteFile(h, rate200_cmd, 5, &nw, NULL);
                    PurgeComm(h, PURGE_RXCLEAR);
                    h_good = h;
                    port_ = c;
                    break;
                }
                CloseHandle(h);
            }

            if (baud_ != 9600) {
                HANDLE h96 = open_serial_win(c, 9600);
                if (h96 != INVALID_HANDLE_VALUE) {
                    if (has_valid_witmotion(h96, 350)) {
                        std::printf("[CamImuCalib] Detected WitMotion IMU on %s @ 9600 baud; upgrading to 115200 @ 200Hz...\n",
                                    c.c_str());
                        DWORD nw = 0;
                        WriteFile(h96, unlock_cmd, 5, &nw, NULL);
                        Sleep(25);
                        WriteFile(h96, rate200_cmd, 5, &nw, NULL);
                        Sleep(25);
                        WriteFile(h96, baud115k_cmd, 5, &nw, NULL);
                        Sleep(50);
                        CloseHandle(h96);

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
                    } else {
                        CloseHandle(h96);
                    }
                }
            }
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
                    for (ssize_t k = 0; k < nr; ++k) if (probe[k] == 0x55) { ok = true; break; }
                }
            }
            if (ok) { fd_good = fd; port_ = c; break; }
            ::close(fd);
        }
        if (fd_good < 0) return false;
        fd_ = fd_good;
        connected_.store(true);
#endif
        running_.store(true);
        worker_ = std::thread(&WitMotionImuDriver::loop, this);
        return true;
    }

    void stop() {
        running_.store(false);
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
#ifdef _WIN32
        if (win_handle_ != nullptr) {
            CloseHandle(reinterpret_cast<HANDLE>(win_handle_));
            win_handle_ = nullptr;
        }
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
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
        Eigen::Vector3d last_acc(0.0, 0.0, kGravityMag);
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
                if (buf[0] != 0x55) { buf.erase(buf.begin()); continue; }
                uint8_t sum = 0;
                for (int i = 0; i < 10; ++i) sum += buf[i];
                if (sum != buf[10]) { buf.erase(buf.begin()); continue; }

                uint8_t pkt[11];
                std::memcpy(pkt, buf.data(), 11);
                buf.erase(buf.begin(), buf.begin() + 11);

                const uint8_t ptype = pkt[1];
                const int16_t v0 = static_cast<int16_t>(static_cast<uint16_t>(pkt[2]) | (static_cast<uint16_t>(pkt[3]) << 8));
                const int16_t v1 = static_cast<int16_t>(static_cast<uint16_t>(pkt[4]) | (static_cast<uint16_t>(pkt[5]) << 8));
                const int16_t v2 = static_cast<int16_t>(static_cast<uint16_t>(pkt[6]) | (static_cast<uint16_t>(pkt[7]) << 8));

                if (ptype == 0x51) {
                    last_acc.x() = (v0 / 32768.0) * 16.0 * kGravityMag;
                    last_acc.y() = (v1 / 32768.0) * 16.0 * kGravityMag;
                    last_acc.z() = (v2 / 32768.0) * 16.0 * kGravityMag;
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
                        double ts = t_arr - (K - 1 - k) * 0.005;
                        if (last_ts >= 0.0 && ts <= last_ts + 0.0005) ts = last_ts + 0.001;
                        last_ts = ts;
                        latest_ts_ = ts;
                        queue_.push_back(RawImuSample{ts, batch[k].wm, batch[k].am});
                        if (queue_.size() > 20000) queue_.pop_front();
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

struct CameraFramePacket {
    uint64_t seq = 0;
    double timestamp = 0.0;
    cv::Mat img0;
    cv::Mat img1;
};

class AsyncCameraDriver {
public:
    AsyncCameraDriver(cv::VideoCapture&& cap, int eye_w, int eye_h, std::function<double()> clock_fn)
        : cap_(std::move(cap)), eye_w_(eye_w), eye_h_(eye_h), clock_fn_(std::move(clock_fn)) {}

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
            const double t_cam = clock_fn_();
            if (!cap_.retrieve(raw) || raw.empty()) continue;

            if (raw.channels() == 3) cv::cvtColor(raw, gray, cv::COLOR_BGR2GRAY);
            else if (raw.channels() == 4) cv::cvtColor(raw, gray, cv::COLOR_BGRA2GRAY);
            else gray = raw;

            CameraFramePacket pkt;
            pkt.seq = ++seq;
            pkt.timestamp = t_cam;

            if (gray.cols >= 2 * gray.rows) {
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
                while (queue_.size() >= 3) queue_.pop_front();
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
    int eye_w_ = 640;
    int eye_h_ = 480;
    std::function<double()> clock_fn_;
    std::atomic<bool> running_{false};
    std::atomic<double> cap_fps_{0.0};
    std::thread worker_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<CameraFramePacket> queue_;
};

// ============================================================================
// Stereo Camera Model & Board Pose Estimation
// ============================================================================
struct StereoCalibData {
    int width = 640;
    int height = 480;
    double square_mm = 25.0;
    double baseline_m = 0.060;
    cv::Mat K0, D0, K1, D1;
    Eigen::Matrix3d R_1to0 = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_1to0 = Eigen::Vector3d(-0.060, 0.0, 0.0);
};

bool load_stereo_calib_yaml(const std::string& path, StereoCalibData& out) {
    std::ifstream chk(path);
    if (!chk.is_open()) return false;
    chk.close();

    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;

    if (!fs["image_width"].empty()) fs["image_width"] >> out.width;
    if (!fs["image_height"].empty()) fs["image_height"] >> out.height;
    if (!fs["square_mm"].empty()) fs["square_mm"] >> out.square_mm;
    if (!fs["baseline_m"].empty()) fs["baseline_m"] >> out.baseline_m;

    fs["K0"] >> out.K0;
    fs["D0"] >> out.D0;
    fs["K1"] >> out.K1;
    fs["D1"] >> out.D1;

    cv::Mat m_R, m_T;
    fs["R_1to0"] >> m_R;
    fs["T_1to0"] >> m_T;
    fs.release();

    if (out.K0.empty() || out.D0.empty()) return false;
    if (m_R.rows == 3 && m_R.cols == 3) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                out.R_1to0(r, c) = m_R.at<double>(r, c);
    }
    if (m_T.total() == 3) {
        cv::Mat rt = m_T.reshape(1, 3);
        out.t_1to0 = Eigen::Vector3d(rt.at<double>(0, 0), rt.at<double>(1, 0), rt.at<double>(2, 0));
        if (out.t_1to0.norm() > 0.01) out.baseline_m = out.t_1to0.norm();
    }
    return true;
}

bool detect_corners_canonical(const cv::Mat& gray, cv::Size pattern_size, bool fast_check, std::vector<cv::Point2f>& corners) {
    int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
    if (fast_check) flags |= cv::CALIB_CB_FAST_CHECK;
    bool ok = cv::findChessboardCorners(gray, pattern_size, corners, flags);
    if (!ok || corners.size() != static_cast<size_t>(pattern_size.width * pattern_size.height)) return false;

    cv::TermCriteria crit(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 20, 1e-3);
    cv::cornerSubPix(gray, corners, cv::Size(5, 5), cv::Size(-1, -1), crit);

    // Canonicalize board orientation for symmetric evenxodd boards if needed
    int cols = pattern_size.width;
    if ((corners[cols - 1] - corners[0]).x < 0.0f) {
        std::reverse(corners.begin(), corners.end());
    }
    return true;
}

double compute_reproj_rmse(const std::vector<cv::Point3f>& obj_pts,
                           const std::vector<cv::Point2f>& img_pts,
                           const Eigen::Matrix3d& R_WtoC,
                           const Eigen::Vector3d& t_WtoC,
                           const cv::Mat& K, const cv::Mat& D) {
    cv::Mat Rm(3, 3, CV_64F), rvec, tvec(3, 1, CV_64F);
    for (int r = 0; r < 3; ++r) {
        tvec.at<double>(r, 0) = t_WtoC(r);
        for (int c = 0; c < 3; ++c) Rm.at<double>(r, c) = R_WtoC(r, c);
    }
    cv::Rodrigues(Rm, rvec);
    std::vector<cv::Point2f> proj;
    cv::projectPoints(obj_pts, rvec, tvec, K, D, proj);
    double sq = 0.0;
    for (size_t i = 0; i < obj_pts.size(); ++i) {
        double dx = img_pts[i].x - proj[i].x;
        double dy = img_pts[i].y - proj[i].y;
        sq += dx * dx + dy * dy;
    }
    return std::sqrt(sq / static_cast<double>(obj_pts.size()));
}

// Joint Stereo PnP Gauss-Newton Refinement (eliminates planar board tilt ambiguity!)
void refine_stereo_pnp(const std::vector<cv::Point3f>& obj_pts,
                       const std::vector<cv::Point2f>& c0,
                       const std::vector<cv::Point2f>& c1,
                       const StereoCalibData& calib,
                       Eigen::Matrix3d& R_WtoC0,
                       Eigen::Vector3d& t_WtoC0) {
    std::vector<cv::Point2f> u0, u1;
    cv::undistortPoints(c0, u0, calib.K0, calib.D0);
    cv::undistortPoints(c1, u1, calib.K1, calib.D1);

    const size_t N = obj_pts.size();
    const double f_px = 0.5 * (calib.K0.at<double>(0, 0) + calib.K0.at<double>(1, 1));

    for (int iter = 0; iter < 6; ++iter) {
        Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();

        for (size_t i = 0; i < N; ++i) {
            Eigen::Vector3d Pw(obj_pts[i].x, obj_pts[i].y, obj_pts[i].z);
            Eigen::Vector3d P0 = R_WtoC0 * Pw + t_WtoC0;
            if (P0.z() < 0.08) continue;

            // Left normalized residual: u0 - [X0/Z0, Y0/Z0]
            {
                double inv_z = 1.0 / P0.z();
                double inv_z2 = inv_z * inv_z;
                Eigen::Vector2d res(P0.x() * inv_z - u0[i].x, P0.y() * inv_z - u0[i].y);
                Eigen::Matrix<double, 2, 3> J_proj;
                J_proj << inv_z, 0.0, -P0.x() * inv_z2,
                          0.0, inv_z, -P0.y() * inv_z2;
                Eigen::Matrix<double, 3, 6> J_se3;
                // P0_new = exp(dphi) * R * Pw + t + dt => dP0/ddphi = -skew(R*Pw), dP0/ddt = I
                J_se3.block<3, 3>(0, 0) = -skew_sym(R_WtoC0 * Pw);
                J_se3.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
                Eigen::Matrix<double, 2, 6> J = f_px * J_proj * J_se3;
                H.noalias() += J.transpose() * J;
                b.noalias() -= J.transpose() * (f_px * res);
            }

            // Right normalized residual: P1 = R_1to0 * P0 + t_1to0
            Eigen::Vector3d P1 = calib.R_1to0 * P0 + calib.t_1to0;
            if (P1.z() > 0.08) {
                double inv_z = 1.0 / P1.z();
                double inv_z2 = inv_z * inv_z;
                Eigen::Vector2d res(P1.x() * inv_z - u1[i].x, P1.y() * inv_z - u1[i].y);
                Eigen::Matrix<double, 2, 3> J_proj;
                J_proj << inv_z, 0.0, -P1.x() * inv_z2,
                          0.0, inv_z, -P1.y() * inv_z2;
                Eigen::Matrix<double, 3, 6> J_se3;
                J_se3.block<3, 3>(0, 0) = -calib.R_1to0 * skew_sym(R_WtoC0 * Pw);
                J_se3.block<3, 3>(0, 3) = calib.R_1to0;
                Eigen::Matrix<double, 2, 6> J = f_px * J_proj * J_se3;
                H.noalias() += J.transpose() * J;
                b.noalias() -= J.transpose() * (f_px * res);
            }
        }
        H.diagonal().array() += 1e-6;
        Eigen::Matrix<double, 6, 1> dx = H.ldlt().solve(b);
        R_WtoC0 = so3_exp(dx.head<3>()) * R_WtoC0;
        t_WtoC0 += dx.tail<3>();
        if (dx.norm() < 1e-7) break;
    }
}

bool estimate_board_pose(const std::vector<cv::Point3f>& obj_pts,
                         const std::vector<cv::Point2f>& c0,
                         const std::vector<cv::Point2f>* c1_opt,
                         const StereoCalibData& calib,
                         Eigen::Matrix3d& out_R_C0toW,
                         Eigen::Vector3d& out_p_C0inW,
                         double& out_reproj_px) {
    cv::Mat rvec, tvec;
    if (!cv::solvePnP(obj_pts, c0, calib.K0, calib.D0, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE)) {
        return false;
    }

    cv::Mat Rm;
    cv::Rodrigues(rvec, Rm);
    Eigen::Matrix3d R_WtoC0;
    Eigen::Vector3d t_WtoC0;
    for (int r = 0; r < 3; ++r) {
        t_WtoC0(r) = tvec.at<double>(r, 0);
        for (int c = 0; c < 3; ++c) R_WtoC0(r, c) = Rm.at<double>(r, c);
    }
    if (t_WtoC0.z() < 0.12 || t_WtoC0.z() > 3.5) return false;

    if (c1_opt != nullptr && c1_opt->size() == c0.size() && !calib.K1.empty()) {
        refine_stereo_pnp(obj_pts, c0, *c1_opt, calib, R_WtoC0, t_WtoC0);
        double rmse0 = compute_reproj_rmse(obj_pts, c0, R_WtoC0, t_WtoC0, calib.K0, calib.D0);
        Eigen::Matrix3d R_WtoC1 = calib.R_1to0 * R_WtoC0;
        Eigen::Vector3d t_WtoC1 = calib.R_1to0 * t_WtoC0 + calib.t_1to0;
        double rmse1 = compute_reproj_rmse(obj_pts, *c1_opt, R_WtoC1, t_WtoC1, calib.K1, calib.D1);
        out_reproj_px = 0.5 * (rmse0 + rmse1);
        if (out_reproj_px > 1.8) return false;
    } else {
        out_reproj_px = compute_reproj_rmse(obj_pts, c0, R_WtoC0, t_WtoC0, calib.K0, calib.D0);
        if (out_reproj_px > 1.3) return false;
    }

    out_R_C0toW = R_WtoC0.transpose();
    out_p_C0inW = -out_R_C0toW * t_WtoC0;
    return true;
}

// ============================================================================
// Camera-IMU Spatial & Temporal Extrinsic Solver
// ============================================================================
struct BoardPoseSample {
    double timestamp = 0.0;
    Eigen::Matrix3d R_C0toW = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_C0inW = Eigen::Vector3d::Zero();
    bool is_stereo = false;
    double reproj_px = 0.0;
};

struct StaticGravityWindow {
    double t_start = 0.0;
    double t_end = 0.0;
    Eigen::Matrix3d R_WtoC0 = Eigen::Matrix3d::Identity();
    Eigen::Vector3d mean_am = Eigen::Vector3d::Zero();
    Eigen::Vector3d mean_wm = Eigen::Vector3d::Zero();
};

struct CamImuCalibResult {
    bool success = false;
    Eigen::Matrix3d R_C0toI = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_C0inI = Eigen::Vector3d::Zero();
    double calib_camimu_dt = 0.0;
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
    Eigen::Vector3d g_up_W = Eigen::Vector3d(0.0, -kGravityMag, 0.0);
    double rot_rmse_deg = 0.0;
    double grav_rmse_mps2 = 0.0;
    double dyn_rmse_mps2 = 0.0;
    int num_rot_pairs = 0;
    int num_static_windows = 0;
    int num_dyn_triplets = 0;
    std::string message;
};

class ContinuousImuBuffer {
public:
    explicit ContinuousImuBuffer(std::vector<RawImuSample> samples) : s_(std::move(samples)) {
        std::sort(s_.begin(), s_.end(), [](const RawImuSample& a, const RawImuSample& b) {
            return a.timestamp < b.timestamp;
        });
    }

    bool empty() const { return s_.size() < 4; }
    double t_min() const { return s_.empty() ? 0.0 : s_.front().timestamp; }
    double t_max() const { return s_.empty() ? 0.0 : s_.back().timestamp; }
    const std::vector<RawImuSample>& samples() const { return s_; }

    bool interp_at(double t, Eigen::Vector3d& wm, Eigen::Vector3d& am) const {
        if (s_.size() < 2 || t < s_.front().timestamp || t > s_.back().timestamp) return false;
        auto it = std::lower_bound(s_.begin(), s_.end(), t, [](const RawImuSample& s, double val) {
            return s.timestamp < val;
        });
        if (it == s_.begin()) {
            wm = it->wm;
            am = it->am;
            return true;
        }
        if (it == s_.end()) {
            wm = s_.back().wm;
            am = s_.back().am;
            return true;
        }
        const auto& s1 = *it;
        const auto& s0 = *(it - 1);
        double dt = s1.timestamp - s0.timestamp;
        double alpha = (dt > 1e-9) ? std::clamp((t - s0.timestamp) / dt, 0.0, 1.0) : 0.0;
        wm = (1.0 - alpha) * s0.wm + alpha * s1.wm;
        am = (1.0 - alpha) * s0.am + alpha * s1.am;
        return true;
    }

    bool integrate_rot(double t0, double t1, const Eigen::Vector3d& bg, Eigen::Matrix3d& out_dR) const {
        if (t1 <= t0 || t0 < t_min() || t1 > t_max()) return false;
        Eigen::Vector3d w0, a0, w1, a1;
        if (!interp_at(t0, w0, a0) || !interp_at(t1, w1, a1)) return false;

        out_dR = Eigen::Matrix3d::Identity();
        double prev_t = t0;
        Eigen::Vector3d prev_w = w0;

        auto it = std::upper_bound(s_.begin(), s_.end(), t0, [](double val, const RawImuSample& s) {
            return val < s.timestamp;
        });
        for (; it != s_.end() && it->timestamp < t1; ++it) {
            double dt = it->timestamp - prev_t;
            if (dt > 1e-9) {
                Eigen::Vector3d w_mid = 0.5 * (prev_w + it->wm) - bg;
                out_dR = out_dR * so3_exp(w_mid * dt);
            }
            prev_t = it->timestamp;
            prev_w = it->wm;
        }
        double dt_last = t1 - prev_t;
        if (dt_last > 1e-9) {
            Eigen::Vector3d w_mid = 0.5 * (prev_w + w1) - bg;
            out_dR = out_dR * so3_exp(w_mid * dt_last);
        }
        return true;
    }

    bool preintegrate_pv(double t0, double t1,
                         const Eigen::Vector3d& bg,
                         const Eigen::Vector3d& ba,
                         Eigen::Matrix3d& out_dR,
                         Eigen::Vector3d& out_dv,
                         Eigen::Vector3d& out_dp) const {
        if (t1 <= t0 || t0 < t_min() || t1 > t_max()) return false;
        Eigen::Vector3d w0, a0, w1, a1;
        if (!interp_at(t0, w0, a0) || !interp_at(t1, w1, a1)) return false;

        out_dR = Eigen::Matrix3d::Identity();
        out_dv = Eigen::Vector3d::Zero();
        out_dp = Eigen::Vector3d::Zero();

        double prev_t = t0;
        Eigen::Vector3d prev_w = w0;
        Eigen::Vector3d prev_a = a0;

        auto step_fn = [&](double cur_t, const Eigen::Vector3d& cur_w, const Eigen::Vector3d& cur_a) {
            double dt = cur_t - prev_t;
            if (dt <= 1e-9) return;
            Eigen::Vector3d w_mid = 0.5 * (prev_w + cur_w) - bg;
            Eigen::Vector3d acc0 = out_dR * (prev_a - ba);
            Eigen::Matrix3d dR_next = out_dR * so3_exp(w_mid * dt);
            Eigen::Vector3d acc1 = dR_next * (cur_a - ba);
            Eigen::Vector3d a_mid = 0.5 * (acc0 + acc1);
            out_dp += out_dv * dt + 0.5 * a_mid * dt * dt;
            out_dv += a_mid * dt;
            out_dR = dR_next;
            prev_t = cur_t;
            prev_w = cur_w;
            prev_a = cur_a;
        };

        auto it = std::upper_bound(s_.begin(), s_.end(), t0, [](double val, const RawImuSample& s) {
            return val < s.timestamp;
        });
        for (; it != s_.end() && it->timestamp < t1; ++it) {
            step_fn(it->timestamp, it->wm, it->am);
        }
        step_fn(t1, w1, a1);
        return true;
    }

private:
    std::vector<RawImuSample> s_;
};

double huber_weight(double r_norm, double delta) {
    if (r_norm <= delta || r_norm < 1e-12) return 1.0;
    return std::sqrt(delta / r_norm);
}

CamImuCalibResult solve_camera_imu_extrinsics(
    const std::vector<BoardPoseSample>& poses,
    const std::vector<RawImuSample>& raw_imus,
    const Eigen::Vector3d& p_C0inI_prior
) {
    CamImuCalibResult res;
    if (poses.size() < 25 || raw_imus.size() < 100) {
        res.message = "Not enough valid checkerboard frames or IMU samples.";
        return res;
    }

    ContinuousImuBuffer imu_buf(raw_imus);
    const double t_imu_min = imu_buf.t_min() + 0.12;
    const double t_imu_max = imu_buf.t_max() - 0.12;

    // 1. Build rotation pairs (consecutive & stride-3) and 3-frame dynamic triplets
    struct RotPair {
        double t0 = 0.0;
        double t1 = 0.0;
        Eigen::Matrix3d dR_C0 = Eigen::Matrix3d::Identity();
        Eigen::Vector3d dtheta_C0 = Eigen::Vector3d::Zero();
    };
    std::vector<RotPair> rot_pairs;

    for (size_t i = 0; i + 1 < poses.size(); ++i) {
        for (size_t step : {size_t(1), size_t(3)}) {
            if (i + step >= poses.size()) continue;
            const auto& p0 = poses[i];
            const auto& p1 = poses[i + step];
            double dt = p1.timestamp - p0.timestamp;
            if (dt < 0.025 || dt > 0.30) continue;
            if (p0.timestamp < t_imu_min || p1.timestamp > t_imu_max) continue;

            Eigen::Matrix3d dR_C = p0.R_C0toW.transpose() * p1.R_C0toW;
            Eigen::Vector3d dth = so3_log(dR_C);
            double rate_dps = (dth.norm() / dt) * (180.0 / M_PI);
            // Ignore excessive motion-blurred turns (>160 deg/s)
            if (rate_dps > 160.0) continue;
            rot_pairs.push_back(RotPair{p0.timestamp, p1.timestamp, dR_C, dth});
        }
    }
    if (rot_pairs.size() < 20) {
        res.message = "Too few continuous rotation pairs (keep checkerboard steadily in view).";
        return res;
    }

    // Check cumulative rotational Fisher information (NEVER divide by N, so stationary holds never dilute excitation!)
    Eigen::Matrix3d info_rot = Eigen::Matrix3d::Zero();
    for (const auto& rp : rot_pairs) {
        info_rot.noalias() += rp.dtheta_C0 * rp.dtheta_C0.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_rot(info_rot);
    if (eig_rot.eigenvalues()(1) < 1e-4) {
        res.message = "Insufficient multi-axis rotation! Please rotate gently around at least 2 axes (Pitch, Yaw, Roll).";
        return res;
    }

    // Prioritize informative rotational pairs (plus uniform coverage) if session is very long
    if (rot_pairs.size() > 750) {
        std::vector<RotPair> filtered;
        filtered.reserve(750);
        for (const auto& rp : rot_pairs) {
            double rate_dps = (rp.dtheta_C0.norm() / (rp.t1 - rp.t0)) * (180.0 / M_PI);
            if (rate_dps >= 4.0) filtered.push_back(rp);
        }
        if (filtered.size() > 750) {
            std::vector<RotPair> sub;
            sub.reserve(750);
            double stride = static_cast<double>(filtered.size()) / 750.0;
            for (int k = 0; k < 750; ++k) sub.push_back(filtered[static_cast<size_t>(k * stride)]);
            rot_pairs.swap(sub);
        } else if (filtered.size() >= 60) {
            rot_pairs.swap(filtered);
        } else {
            std::vector<RotPair> sub;
            sub.reserve(750);
            double stride = static_cast<double>(rot_pairs.size()) / 750.0;
            for (int k = 0; k < 750; ++k) sub.push_back(rot_pairs[static_cast<size_t>(k * stride)]);
            rot_pairs.swap(sub);
        }
    }

    // 2. Extract quasi-static windows (handheld-friendly tolerances) for initial gyro bias & gravity alignment
    std::vector<StaticGravityWindow> static_wins;
    for (size_t i = 0; i + 3 < poses.size(); ++i) {
        const auto& pa = poses[i];
        size_t j = i;
        while (j + 1 < poses.size() && poses[j + 1].timestamp - pa.timestamp < 0.32) ++j;
        if (j < i + 3) continue;
        double dur = poses[j].timestamp - pa.timestamp;
        if (dur < 0.16 || dur > 0.48) continue;
        if (pa.timestamp < t_imu_min || poses[j].timestamp > t_imu_max) continue;

        double max_ang_deg = 0.0;
        double max_pos_m = 0.0;
        for (size_t k = i + 1; k <= j; ++k) {
            double ang = so3_log(pa.R_C0toW.transpose() * poses[k].R_C0toW).norm() * (180.0 / M_PI);
            double dp = (poses[k].p_C0inW - pa.p_C0inW).norm();
            max_ang_deg = std::max(max_ang_deg, ang);
            max_pos_m = std::max(max_pos_m, dp);
        }
        if (max_ang_deg > 2.4 || max_pos_m > 0.016) continue;

        // Gather IMU samples inside [pa.timestamp, poses[j].timestamp]
        Eigen::Vector3d sum_w = Eigen::Vector3d::Zero();
        Eigen::Vector3d sum_a = Eigen::Vector3d::Zero();
        double max_w_dps = 0.0;
        int cnt = 0;
        for (const auto& im : imu_buf.samples()) {
            if (im.timestamp < pa.timestamp) continue;
            if (im.timestamp > poses[j].timestamp) break;
            sum_w += im.wm;
            sum_a += im.am;
            max_w_dps = std::max(max_w_dps, im.wm.norm() * (180.0 / M_PI));
            cnt++;
        }
        if (cnt < 12 || max_w_dps > 11.0) continue;
        Eigen::Vector3d mean_w = sum_w / cnt;
        Eigen::Vector3d mean_a = sum_a / cnt;
        if (std::abs(mean_a.norm() - kGravityMag) > 0.85) continue;

        // Average camera rotation R_WtoC0 over [i..j]
        Eigen::Matrix3d sum_R = Eigen::Matrix3d::Zero();
        for (size_t k = i; k <= j; ++k) sum_R += poses[k].R_C0toW.transpose();
        StaticGravityWindow sw;
        sw.t_start = pa.timestamp;
        sw.t_end = poses[j].timestamp;
        sw.R_WtoC0 = project_so3(sum_R);
        sw.mean_am = mean_a;
        sw.mean_wm = mean_w;
        static_wins.push_back(sw);
        i = j; // non-overlapping static windows
    }
    if (static_wins.size() > 120) {
        std::vector<StaticGravityWindow> sub;
        sub.reserve(120);
        double stride = static_cast<double>(static_wins.size()) / 120.0;
        for (int k = 0; k < 120; ++k) sub.push_back(static_wins[static_cast<size_t>(k * stride)]);
        static_wins.swap(sub);
    }

    Eigen::Vector3d bg_init = Eigen::Vector3d::Zero();
    if (!static_wins.empty()) {
        for (const auto& sw : static_wins) bg_init += sw.mean_wm;
        bg_init /= static_cast<double>(static_wins.size());
    }

    // 3. Build 3-frame dynamic preintegration triplets (~0.25s intervals)
    struct DynTriplet {
        size_t ia = 0, ib = 0, ic = 0;
    };
    std::vector<DynTriplet> triplets;
    for (size_t ia = 0; ia + 4 < poses.size(); ia += 2) {
        if (poses[ia].timestamp < t_imu_min) continue;
        // Find ib ~ +0.24s, ic ~ +0.48s
        size_t ib = ia + 1;
        while (ib < poses.size() && (poses[ib].timestamp - poses[ia].timestamp) < 0.20) ++ib;
        if (ib >= poses.size()) break;
        double T1 = poses[ib].timestamp - poses[ia].timestamp;
        if (T1 < 0.16 || T1 > 0.42) continue;

        size_t ic = ib + 1;
        while (ic < poses.size() && (poses[ic].timestamp - poses[ib].timestamp) < 0.20) ++ic;
        if (ic >= poses.size()) break;
        double T2 = poses[ic].timestamp - poses[ib].timestamp;
        if (T2 < 0.16 || T2 > 0.42) continue;
        if (poses[ic].timestamp > t_imu_max) continue;
        // Avoid mixing mono-PnP and stereo-PnP depth steps within the same triplet
        if (poses[ia].is_stereo != poses[ib].is_stereo || poses[ib].is_stereo != poses[ic].is_stereo) continue;

        triplets.push_back(DynTriplet{ia, ib, ic});
    }
    if (triplets.size() > 400) {
        std::vector<DynTriplet> active_tr;
        active_tr.reserve(triplets.size());
        for (const auto& tr : triplets) {
            double dp = (poses[tr.ic].p_C0inW - poses[tr.ia].p_C0inW).norm();
            double da = so3_log(poses[tr.ia].R_C0toW.transpose() * poses[tr.ic].R_C0toW).norm();
            if (dp > 0.008 || da > 0.03) active_tr.push_back(tr);
        }
        const auto& src = (active_tr.size() >= 60) ? active_tr : triplets;
        if (src.size() > 400) {
            std::vector<DynTriplet> sub;
            sub.reserve(400);
            double stride = static_cast<double>(src.size()) / 400.0;
            for (int k = 0; k < 400; ++k) sub.push_back(src[static_cast<size_t>(k * stride)]);
            triplets.swap(sub);
        } else {
            triplets = src;
        }
    }

    // 4. Coarse Grid Search over td in [-0.070, +0.070] s + Closed-Form Wahba SVD for R_C0toI
    double best_td = 0.0;
    double best_cost = 1e18;
    Eigen::Matrix3d best_R = Eigen::Matrix3d::Identity();

    for (int step_ms = -70; step_ms <= 70; step_ms += 2) {
        const double cand_td = step_ms * 0.001;
        Eigen::Matrix3d H_wahba = Eigen::Matrix3d::Zero();
        int valid = 0;

        for (const auto& rp : rot_pairs) {
            if (rp.dtheta_C0.norm() < 0.006) continue; // >0.35 deg for clean rotation axis
            Eigen::Matrix3d dR_I;
            if (!imu_buf.integrate_rot(rp.t0 + cand_td, rp.t1 + cand_td, bg_init, dR_I)) continue;
            Eigen::Vector3d dtheta_I = so3_log(dR_I);
            H_wahba.noalias() += dtheta_I * rp.dtheta_C0.transpose();
            valid++;
        }
        if (valid < 10) continue;

        Eigen::Matrix3d R_cand = project_so3(H_wahba);
        double cost = 0.0;
        for (const auto& rp : rot_pairs) {
            Eigen::Matrix3d dR_I;
            if (!imu_buf.integrate_rot(rp.t0 + cand_td, rp.t1 + cand_td, bg_init, dR_I)) continue;
            Eigen::Vector3d err = so3_log(dR_I.transpose() * R_cand * rp.dR_C0 * R_cand.transpose());
            double dt = rp.t1 - rp.t0;
            Eigen::Vector3d w_err = err / dt; // rad/s
            double n = w_err.norm();
            cost += (n <= 0.15) ? (0.5 * n * n) : (0.15 * (n - 0.075));
        }
        if (cost < best_cost) {
            best_cost = cost;
            best_td = cand_td;
            best_R = R_cand;
        }
    }

    // 5. Initial World Upward Gravity Direction g_unit_W
    Eigen::Vector3d g_sum_W = Eigen::Vector3d::Zero();
    if (!static_wins.empty()) {
        for (const auto& sw : static_wins) {
            g_sum_W += sw.R_WtoC0.transpose() * (best_R.transpose() * sw.mean_am);
        }
    } else {
        for (const auto& p : poses) {
            Eigen::Vector3d w_i, a_i;
            if (imu_buf.interp_at(p.timestamp + best_td, w_i, a_i)) {
                g_sum_W += p.R_C0toW * (best_R.transpose() * a_i);
            }
        }
    }
    if (g_sum_W.norm() < 1e-6) g_sum_W = Eigen::Vector3d(0.0, -1.0, 0.0);
    Eigen::Vector3d g_unit_W = g_sum_W.normalized();

    // 6. Tightly-Coupled Nonlinear Levenberg-Marquardt Optimization on SO(3) x S^2 x R^10 (15 DoF)
    // State x:
    //   [0..2]  : dtheta on R_C0toI   (R_new = exp(dtheta) * R_C0toI)
    //   [3..4]  : dphi_g on g_unit_W  (g_new = s2_boxplus(g_unit_W, dphi_g))
    //   [5]     : d_td                (td_new = td + d_td)
    //   [6..8]  : d_p                 (p_C0inI_new = p_C0inI + d_p)
    //   [9..11] : d_bg                (bg_new = bg + d_bg)
    //   [12..14]: d_ba                (ba_new = ba + d_ba)
    struct OptState {
        Eigen::Matrix3d R_C0toI;
        Eigen::Vector3d g_unit_W;
        double td;
        Eigen::Vector3d p_C0inI;
        Eigen::Vector3d bg;
        Eigen::Vector3d ba;
    };

    OptState st;
    st.R_C0toI = best_R;
    st.g_unit_W = g_unit_W;
    st.td = best_td;
    st.p_C0inI = p_C0inI_prior;
    st.bg = bg_init;
    st.ba = Eigen::Vector3d::Zero();

    auto apply_delta = [](const OptState& s, const Eigen::Matrix<double, 15, 1>& dx) -> OptState {
        OptState out = s;
        out.R_C0toI = project_so3(so3_exp(dx.segment<3>(0)) * s.R_C0toI);
        out.g_unit_W = s2_boxplus(s.g_unit_W, dx.segment<2>(3));
        out.td = std::clamp(s.td + dx(5), -0.10, 0.10);
        out.p_C0inI = s.p_C0inI + dx.segment<3>(6);
        out.bg = s.bg + dx.segment<3>(9);
        out.ba = s.ba + dx.segment<3>(12);
        return out;
    };

    const double sigma_rot_rps = 0.035;   // ~2.0 deg/s angular rate std
    const double sigma_grav    = 0.045;   // ~0.045 m/s^2 averaged static gravity std
    const double sigma_dyn     = 0.220;   // ~0.22 m/s^2 3-frame rolling-shutter dynamic accel std
    const double sigma_p_prior = 0.008;   // 8 mm physical lever-arm prior std around rig geometry
    const double sigma_ba_prior = 0.250;  // 0.25 m/s^2 accel bias prior std
    const double sigma_bg_prior = 0.080;  // 0.08 rad/s gyro bias prior std

    auto eval_residuals = [&](const OptState& s, bool apply_huber) -> Eigen::VectorXd {
        const size_t dim = rot_pairs.size() * 3 + static_wins.size() * 3 + triplets.size() * 3 + 9;
        Eigen::VectorXd r = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dim));
        Eigen::Index idx = 0;

        const Eigen::Vector3d g_up = kGravityMag * s.g_unit_W;
        const Eigen::Matrix3d R_ItoC0 = s.R_C0toI.transpose();

        // Block A: Gyro-Camera SO(3) rotation rate residuals
        for (const auto& rp : rot_pairs) {
            Eigen::Matrix3d dR_I;
            if (imu_buf.integrate_rot(rp.t0 + s.td, rp.t1 + s.td, s.bg, dR_I)) {
                double dt = rp.t1 - rp.t0;
                Eigen::Vector3d e_rps = so3_log(dR_I.transpose() * s.R_C0toI * rp.dR_C0 * R_ItoC0) / dt;
                Eigen::Vector3d rn = e_rps / sigma_rot_rps;
                double w = apply_huber ? huber_weight(rn.norm(), 2.5) : 1.0;
                r.segment<3>(idx) = w * rn;
            }
            idx += 3;
        }

        // Block B: Static multi-pose gravity alignment residuals
        for (const auto& sw : static_wins) {
            Eigen::Vector3d e_g = (sw.mean_am - s.ba) - s.R_C0toI * (sw.R_WtoC0 * g_up);
            Eigen::Vector3d rn = e_g / sigma_grav;
            double w = apply_huber ? huber_weight(rn.norm(), 2.5) : 1.0;
            r.segment<3>(idx) = w * rn;
            idx += 3;
        }

        // Block C: 3-Frame dynamic IMU preintegration translation+lever-arm+gravity residuals
        const Eigen::Vector3d p_IinC0 = -R_ItoC0 * s.p_C0inI;
        for (const auto& tr : triplets) {
            const auto& pa = poses[tr.ia];
            const auto& pb = poses[tr.ib];
            const auto& pc = poses[tr.ic];
            const double T1 = pb.timestamp - pa.timestamp;
            const double T2 = pc.timestamp - pb.timestamp;

            Eigen::Matrix3d dR1, dR2;
            Eigen::Vector3d dv1, dp1, dv2, dp2;
            if (imu_buf.preintegrate_pv(pa.timestamp + s.td, pb.timestamp + s.td, s.bg, s.ba, dR1, dv1, dp1) &&
                imu_buf.preintegrate_pv(pb.timestamp + s.td, pc.timestamp + s.td, s.bg, s.ba, dR2, dv2, dp2)) {
                Eigen::Vector3d pI_a = pa.p_C0inW + pa.R_C0toW * p_IinC0;
                Eigen::Vector3d pI_b = pb.p_C0inW + pb.R_C0toW * p_IinC0;
                Eigen::Vector3d pI_c = pc.p_C0inW + pc.R_C0toW * p_IinC0;

                Eigen::Matrix3d R_ItoW_a = pa.R_C0toW * R_ItoC0;
                Eigen::Matrix3d R_ItoW_b = pb.R_C0toW * R_ItoC0;

                Eigen::Vector3d lhs = (pI_c - pI_b) / T2 - (pI_b - pI_a) / T1;
                Eigen::Vector3d rhs = -0.5 * g_up * (T1 + T2)
                                      + R_ItoW_a * dv1
                                      + (R_ItoW_b * dp2) / T2
                                      - (R_ItoW_a * dp1) / T1;
                Eigen::Vector3d e_acc = (lhs - rhs) / (0.5 * (T1 + T2));
                Eigen::Vector3d rn = e_acc / sigma_dyn;
                double w = apply_huber ? huber_weight(rn.norm(), 2.5) : 1.0;
                r.segment<3>(idx) = w * rn;
            }
            idx += 3;
        }

        // Block D: Regularization priors for lever-arm and biases
        r.segment<3>(idx)     = (s.p_C0inI - p_C0inI_prior) / sigma_p_prior;
        r.segment<3>(idx + 3) = (s.bg - bg_init) / sigma_bg_prior;
        r.segment<3>(idx + 6) = s.ba / sigma_ba_prior;
        return r;
    };

    double lambda = 1e-3;
    Eigen::VectorXd r_cur = eval_residuals(st, true);
    double cost_cur = 0.5 * r_cur.squaredNorm();

    const double eps_step[15] = {
        1e-5, 1e-5, 1e-5,   // dtheta
        1e-5, 1e-5,         // dphi_g
        2e-5,               // d_td (0.02 ms central diff over smooth interpolated endpoints)
        1e-5, 1e-5, 1e-5,   // d_p
        1e-5, 1e-5, 1e-5,   // d_bg
        1e-5, 1e-5, 1e-5    // d_ba
    };

    for (int iter = 0; iter < 22; ++iter) {
        Eigen::MatrixXd J(r_cur.size(), 15);
        for (int j = 0; j < 15; ++j) {
            Eigen::Matrix<double, 15, 1> dp = Eigen::Matrix<double, 15, 1>::Zero();
            dp(j) = eps_step[j];
            Eigen::VectorXd r_pos = eval_residuals(apply_delta(st, dp), true);
            Eigen::VectorXd r_neg = eval_residuals(apply_delta(st, -dp), true);
            J.col(j) = (r_pos - r_neg) / (2.0 * eps_step[j]);
        }

        Eigen::Matrix<double, 15, 15> H = J.transpose() * J;
        Eigen::Matrix<double, 15, 1> g = -J.transpose() * r_cur;

        bool accepted = false;
        for (int lm_try = 0; lm_try < 8; ++lm_try) {
            Eigen::Matrix<double, 15, 15> H_lm = H;
            for (int d = 0; d < 15; ++d) {
                H_lm(d, d) += lambda * std::max(1.0, H(d, d));
            }
            Eigen::Matrix<double, 15, 1> dx = H_lm.ldlt().solve(g);
            OptState cand = apply_delta(st, dx);
            Eigen::VectorXd r_cand = eval_residuals(cand, true);
            double cost_cand = 0.5 * r_cand.squaredNorm();

            if (cost_cand < cost_cur) {
                st = cand;
                r_cur = r_cand;
                double rel_impr = (cost_cur - cost_cand) / std::max(1.0, cost_cur);
                cost_cur = cost_cand;
                lambda = std::max(1e-6, lambda * 0.35);
                accepted = true;
                if (dx.norm() < 1e-6 || rel_impr < 1e-6) iter = 100;
                break;
            } else {
                lambda = std::min(1e5, lambda * 4.0);
            }
        }
        if (!accepted) break;
    }

    // Clamp lever arm within realistic +/-2.0 cm mounting tolerance of physical rig geometry
    for (int k = 0; k < 3; ++k) {
        st.p_C0inI(k) = std::clamp(st.p_C0inI(k), p_C0inI_prior(k) - 0.020, p_C0inI_prior(k) + 0.020);
    }

    // Compute final physical RMSE diagnostics (unweighted)
    double sq_rot = 0.0;
    int cnt_rot = 0;
    for (const auto& rp : rot_pairs) {
        Eigen::Matrix3d dR_I;
        if (imu_buf.integrate_rot(rp.t0 + st.td, rp.t1 + st.td, st.bg, dR_I)) {
            Eigen::Vector3d e_deg = so3_log(dR_I.transpose() * st.R_C0toI * rp.dR_C0 * st.R_C0toI.transpose()) * (180.0 / M_PI);
            sq_rot += e_deg.squaredNorm();
            cnt_rot++;
        }
    }

    double sq_grav = 0.0;
    const Eigen::Vector3d g_up = kGravityMag * st.g_unit_W;
    for (const auto& sw : static_wins) {
        Eigen::Vector3d e_g = (sw.mean_am - st.ba) - st.R_C0toI * (sw.R_WtoC0 * g_up);
        sq_grav += e_g.squaredNorm();
    }

    double sq_dyn = 0.0;
    int cnt_dyn = 0;
    const Eigen::Matrix3d R_ItoC0 = st.R_C0toI.transpose();
    const Eigen::Vector3d p_IinC0 = -R_ItoC0 * st.p_C0inI;
    for (const auto& tr : triplets) {
        const auto& pa = poses[tr.ia];
        const auto& pb = poses[tr.ib];
        const auto& pc = poses[tr.ic];
        double T1 = pb.timestamp - pa.timestamp;
        double T2 = pc.timestamp - pb.timestamp;
        Eigen::Matrix3d dR1, dR2;
        Eigen::Vector3d dv1, dp1, dv2, dp2;
        if (imu_buf.preintegrate_pv(pa.timestamp + st.td, pb.timestamp + st.td, st.bg, st.ba, dR1, dv1, dp1) &&
            imu_buf.preintegrate_pv(pb.timestamp + st.td, pc.timestamp + st.td, st.bg, st.ba, dR2, dv2, dp2)) {
            Eigen::Vector3d pI_a = pa.p_C0inW + pa.R_C0toW * p_IinC0;
            Eigen::Vector3d pI_b = pb.p_C0inW + pb.R_C0toW * p_IinC0;
            Eigen::Vector3d pI_c = pc.p_C0inW + pc.R_C0toW * p_IinC0;
            Eigen::Matrix3d R_ItoW_a = pa.R_C0toW * R_ItoC0;
            Eigen::Matrix3d R_ItoW_b = pb.R_C0toW * R_ItoC0;
            Eigen::Vector3d lhs = (pI_c - pI_b) / T2 - (pI_b - pI_a) / T1;
            Eigen::Vector3d rhs = -0.5 * g_up * (T1 + T2) + R_ItoW_a * dv1 + (R_ItoW_b * dp2) / T2 - (R_ItoW_a * dp1) / T1;
            Eigen::Vector3d e_acc = (lhs - rhs) / (0.5 * (T1 + T2));
            sq_dyn += e_acc.squaredNorm();
            cnt_dyn++;
        }
    }

    res.success = true;
    res.R_C0toI = project_so3(st.R_C0toI);
    res.p_C0inI = st.p_C0inI;
    res.calib_camimu_dt = st.td;
    res.bg = st.bg;
    res.ba = st.ba;
    res.g_up_W = g_up;
    res.rot_rmse_deg = (cnt_rot > 0) ? std::sqrt(sq_rot / cnt_rot) : 0.0;
    res.grav_rmse_mps2 = (!static_wins.empty()) ? std::sqrt(sq_grav / static_wins.size()) : 0.0;
    res.dyn_rmse_mps2 = (cnt_dyn > 0) ? std::sqrt(sq_dyn / cnt_dyn) : 0.0;
    res.num_rot_pairs = cnt_rot;
    res.num_static_windows = static_cast<int>(static_wins.size());
    res.num_dyn_triplets = cnt_dyn;
    res.message = "OK";
    return res;
}

bool save_cam_imu_yaml(const std::string& out_path, const CamImuCalibResult& res, int num_frames) {
    cv::FileStorage fs(out_path, cv::FileStorage::WRITE);
    if (!fs.isOpened()) return false;

    cv::Mat m_R(3, 3, CV_64F);
    cv::Mat m_p(3, 1, CV_64F);
    cv::Mat m_T(4, 4, CV_64F, cv::Scalar(0.0));
    cv::Mat m_bg(3, 1, CV_64F);
    cv::Mat m_ba(3, 1, CV_64F);

    for (int r = 0; r < 3; ++r) {
        m_p.at<double>(r, 0) = res.p_C0inI(r);
        m_T.at<double>(r, 3) = res.p_C0inI(r);
        m_bg.at<double>(r, 0) = res.bg(r);
        m_ba.at<double>(r, 0) = res.ba(r);
        for (int c = 0; c < 3; ++c) {
            m_R.at<double>(r, c) = res.R_C0toI(r, c);
            m_T.at<double>(r, c) = res.R_C0toI(r, c);
        }
    }
    m_T.at<double>(3, 3) = 1.0;

    fs << "num_valid_frames" << num_frames;
    fs << "num_static_windows" << res.num_static_windows;
    fs << "rot_rmse_deg" << res.rot_rmse_deg;
    fs << "grav_rmse_mps2" << res.grav_rmse_mps2;
    fs << "dyn_rmse_mps2" << res.dyn_rmse_mps2;
    fs << "calib_camimu_dt" << res.calib_camimu_dt;
    fs << "R_C0toI" << m_R;
    fs << "p_C0inI" << m_p;
    fs << "T_C0toI" << m_T;
    fs << "gyro_bias_rps" << m_bg;
    fs << "accel_bias_mps2" << m_ba;
    fs.release();
    return true;
}

// ============================================================================
// Synthetic SE(3) Ground-Truth Verification (--self_test)
// ============================================================================
int run_synthetic_self_test() {
    std::printf("[CamImuCalib] Running synthetic SE(3) Camera-IMU extrinsic self-test...\n");

    Eigen::Matrix3d R_nom;
    R_nom << 1.0,  0.0,  0.0,
             0.0, -1.0,  0.0,
             0.0,  0.0, -1.0;
    const double deg2rad = M_PI / 180.0;
    const Eigen::Vector3d gt_mount_err_deg(3.7, -2.6, 4.2);
    const Eigen::Matrix3d gt_R_C0toI = so3_exp(gt_mount_err_deg * deg2rad) * R_nom;
    const Eigen::Vector3d gt_p_C0inI(-0.033, 0.014, -0.029);
    const double gt_td = 0.0042; // +4.2 ms
    const Eigen::Vector3d gt_bg(0.012, -0.009, 0.006);
    const Eigen::Vector3d gt_ba(-0.11, 0.07, -0.05);
    const Eigen::Vector3d gt_g_up_W = Eigen::Vector3d(0.06, -0.98, 0.19).normalized() * kGravityMag;

    // Smooth analytic trajectory with both static holds (4 poses) and 3-axis smooth excitation
    auto eval_cam_traj = [](double t, Eigen::Matrix3d& R_C0toW, Eigen::Vector3d& p_C0inW) {
        auto smooth_env = [](double x, double a, double b) {
            if (x <= a || x >= b) return 0.0;
            double u = (x - a) / (b - a);
            return 0.5 * (1.0 - std::cos(2.0 * M_PI * u));
        };
        // 0..2s static0, 2..14s dynamic, 14..16s static1, 16..18s static2, 18..20s static3, 20..26s dynamic
        double e1 = smooth_env(t, 2.0, 14.0);
        double e2 = smooth_env(t, 20.0, 26.0);
        double s1 = smooth_env(t, 13.8, 16.5);
        double s2 = smooth_env(t, 16.3, 19.0);
        double s3 = smooth_env(t, 18.8, 20.5);

        Eigen::Vector3d rpy(
            0.38 * std::sin(1.7 * t) * e1 + 0.35 * std::sin(2.1 * t) * e2 + 0.42 * s1 - 0.38 * s2,
            0.40 * std::sin(1.3 * t + 0.4) * e1 + 0.32 * std::cos(1.8 * t) * e2 + 0.36 * s2 + 0.30 * s3,
            0.44 * std::sin(1.1 * t + 1.1) * e1 + 0.36 * std::sin(1.5 * t) * e2 - 0.40 * s3
        );
        R_C0toW = so3_exp(Eigen::Vector3d(0, 0, rpy.z()))
                * so3_exp(Eigen::Vector3d(0, rpy.y(), 0))
                * so3_exp(Eigen::Vector3d(rpy.x(), 0, 0));
        p_C0inW = Eigen::Vector3d(
            0.16 * std::sin(1.5 * t) * (e1 + e2),
            0.14 * std::sin(1.9 * t + 0.7) * (e1 + e2),
            -0.55 + 0.12 * std::sin(1.2 * t + 0.3) * (e1 + e2)
        );
    };

    auto eval_imu_pose = [&](double t_phys, Eigen::Matrix3d& R_ItoW, Eigen::Vector3d& p_IinW) {
        Eigen::Matrix3d R_C0toW;
        Eigen::Vector3d p_C0inW;
        eval_cam_traj(t_phys, R_C0toW, p_C0inW);
        R_ItoW = R_C0toW * gt_R_C0toI.transpose();
        p_IinW = p_C0inW - R_C0toW * gt_R_C0toI.transpose() * gt_p_C0inI;
    };

    std::mt19937 rng(42);
    std::normal_distribution<double> n01(0.0, 1.0);

    // Simulate 150 seconds total (26s active + 124s stationary holds, just like a long handheld session!)
    std::vector<RawImuSample> imus;
    const double h = 1e-4;
    for (int k = 0; k <= 1500 * 20; ++k) {
        double t_stamp = k * 0.005;          // IMU stamped time t_imu = t_phys + gt_td
        double t_phys = t_stamp - gt_td;     // Camera clock is t_cam = t_phys => t_imu = t_cam + gt_td
        Eigen::Matrix3d R_m, R_0, R_p;
        Eigen::Vector3d p_m, p_0, p_p;
        eval_imu_pose(t_phys - h, R_m, p_m);
        eval_imu_pose(t_phys,     R_0, p_0);
        eval_imu_pose(t_phys + h, R_p, p_p);

        Eigen::Vector3d wm_true = so3_log(R_m.transpose() * R_p) / (2.0 * h);
        Eigen::Vector3d acc_W = (p_p - 2.0 * p_0 + p_m) / (h * h);
        Eigen::Vector3d am_true = R_0.transpose() * (acc_W + gt_g_up_W);

        RawImuSample s;
        s.timestamp = t_stamp;
        s.wm = wm_true + gt_bg + 0.0015 * Eigen::Vector3d(n01(rng), n01(rng), n01(rng));
        s.am = am_true + gt_ba + 0.015  * Eigen::Vector3d(n01(rng), n01(rng), n01(rng));
        imus.push_back(s);
    }

    std::vector<BoardPoseSample> poses;
    for (double t_cam = 0.25; t_cam <= 149.5; t_cam += 0.064) {
        BoardPoseSample ps;
        ps.timestamp = t_cam;
        eval_cam_traj(t_cam, ps.R_C0toW, ps.p_C0inW);
        ps.R_C0toW = ps.R_C0toW * so3_exp(0.0006 * Eigen::Vector3d(n01(rng), n01(rng), n01(rng)));
        ps.p_C0inW += 0.0005 * Eigen::Vector3d(n01(rng), n01(rng), n01(rng));
        ps.is_stereo = true;
        poses.push_back(ps);
    }

    Eigen::Vector3d p_prior(-0.030, 0.010, -0.025);
    CamImuCalibResult out = solve_camera_imu_extrinsics(poses, imus, p_prior);
    if (!out.success) {
        std::cerr << "[FAIL] Self-test solver failed: " << out.message << "\n";
        return 1;
    }

    double rot_err_deg = so3_log(gt_R_C0toI.transpose() * out.R_C0toI).norm() * (180.0 / M_PI);
    double td_err_ms = std::abs(out.calib_camimu_dt - gt_td) * 1000.0;
    double p_err_mm = (out.p_C0inI - gt_p_C0inI).norm() * 1000.0;
    double bg_err = (out.bg - gt_bg).norm();
    double ba_err = (out.ba - gt_ba).norm();

    std::printf("  -> Rotation Error : %.4f deg  (target < 0.10 deg)\n", rot_err_deg);
    std::printf("  -> Time Offset Err: %.3f ms   (est %+.3f ms vs gt %+.3f ms)\n",
                td_err_ms, out.calib_camimu_dt * 1000.0, gt_td * 1000.0);
    std::printf("  -> Lever Arm Error: %.2f mm   (est [%.1f, %.1f, %.1f] mm vs gt [%.1f, %.1f, %.1f] mm)\n",
                p_err_mm,
                out.p_C0inI.x() * 1000.0, out.p_C0inI.y() * 1000.0, out.p_C0inI.z() * 1000.0,
                gt_p_C0inI.x() * 1000.0, gt_p_C0inI.y() * 1000.0, gt_p_C0inI.z() * 1000.0);
    std::printf("  -> Gyro Bias Err  : %.5f rad/s | Accel Bias Err: %.4f m/s^2\n", bg_err, ba_err);

    if (rot_err_deg > 0.15 || td_err_ms > 1.0 || p_err_mm > 5.0) {
        std::cerr << "[FAIL] Self-test accuracy threshold not met!\n";
        return 1;
    }
    std::printf("[PASS] Camera-IMU extrinsic solver verified successfully!\n");
    return 0;
}

// ============================================================================
// HUD Progress Bar Helper
// ============================================================================
void draw_progress_bar(cv::Mat& img, int x, int y, int w, int h, double ratio, const std::string& label, cv::Scalar color) {
    ratio = std::clamp(ratio, 0.0, 1.0);
    cv::rectangle(img, cv::Rect(x, y, w, h), cv::Scalar(45, 45, 50), cv::FILLED);
    int fill_w = static_cast<int>(std::round(w * ratio));
    if (fill_w > 0) {
        cv::rectangle(img, cv::Rect(x, y, fill_w, h), color, cv::FILLED);
    }
    cv::rectangle(img, cv::Rect(x, y, w, h), cv::Scalar(120, 120, 130), 1);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s  %3.0f%%", label.c_str(), ratio * 100.0);
    cv::putText(img, buf, cv::Point(x + 8, y + h - 6), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(245, 245, 245), 1, cv::LINE_AA);
}

} // namespace

int main(int argc, char** argv) {
    std::string root = resolve_project_root();
    std::string calib_dir = root + "/calib_data";
    std::string config_dir = root + "/config";
    ensure_dir(calib_dir);
    ensure_dir(config_dir);

    int cam_id = 1;
    bool cam_explicit = false;
    std::string imu_port = "COM6";
    int imu_baud = 115200;
    int inner_cols = 11;
    int inner_rows = 8;
    double square_mm = 25.0;
    bool cols_explicit = false;
    bool rows_explicit = false;
    bool sq_explicit = false;
    double max_duration_s = 0.0;
    bool no_gui = false;
    bool self_test = false;
    bool replay_session = false;
    std::string stereo_yaml = config_dir + "/stereo_calib.yaml";
    std::string out_yaml = config_dir + "/cam_imu_calib.yaml";
    std::string session_bin = calib_dir + "/last_cam_imu_session.bin";

    {
        std::ifstream mfs(calib_dir + "/board_meta.txt");
        if (mfs.is_open()) {
            int mc = 0, mr = 0;
            double msq = 0.0;
            if ((mfs >> mc >> mr >> msq) && mc >= 3 && mr >= 3 && msq >= 3.0) {
                inner_cols = mc;
                inner_rows = mr;
                square_mm = msq;
            }
        }
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self_test") self_test = true;
        else if (a == "--replay") replay_session = true;
        else if (a == "--cam" && i + 1 < argc) { cam_id = std::atoi(argv[++i]); cam_explicit = true; }
        else if (a == "--imu" && i + 1 < argc) imu_port = argv[++i];
        else if (a == "--baud" && i + 1 < argc) imu_baud = std::atoi(argv[++i]);
        else if (a == "--cols" && i + 1 < argc) { inner_cols = std::max(3, std::atoi(argv[++i])); cols_explicit = true; }
        else if (a == "--rows" && i + 1 < argc) { inner_rows = std::max(3, std::atoi(argv[++i])); rows_explicit = true; }
        else if (a == "--square_mm" && i + 1 < argc) { square_mm = std::max(2.0, std::atof(argv[++i])); sq_explicit = true; }
        else if (a == "--duration" && i + 1 < argc) max_duration_s = std::atof(argv[++i]);
        else if (a == "--stereo_calib" && i + 1 < argc) stereo_yaml = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_yaml = argv[++i];
        else if (a == "--no_gui" || a == "--headless") no_gui = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: calibrate_cam_imu_win.exe [--cam 1] [--imu COM6] [--baud 115200]\n"
                      << "                                 [--cols 11] [--rows 8] [--square_mm 25]\n"
                      << "                                 [--out <yaml>] [--self_test]\n";
            return 0;
        }
    }

    if (self_test) {
        return run_synthetic_self_test();
    }

    StereoCalibData stereo_calib;
    if (!load_stereo_calib_yaml(stereo_yaml, stereo_calib)) {
        std::cerr << "[ERROR] Could not load stereo intrinsics from: " << stereo_yaml << "\n"
                  << "        Please calibrate stereo intrinsics first using calibrate_stereo_win.exe!\n";
        return 1;
    }
    if (!sq_explicit && stereo_calib.square_mm >= 3.0) {
        square_mm = stereo_calib.square_mm;
    }

    auto save_session_bin = [](const std::string& path,
                               const std::vector<BoardPoseSample>& poses,
                               const std::vector<RawImuSample>& imus) {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return;
        uint64_t np = poses.size(), ni = imus.size();
        ofs.write(reinterpret_cast<const char*>(&np), sizeof(np));
        ofs.write(reinterpret_cast<const char*>(&ni), sizeof(ni));
        if (np > 0) ofs.write(reinterpret_cast<const char*>(poses.data()), static_cast<std::streamsize>(np * sizeof(BoardPoseSample)));
        if (ni > 0) ofs.write(reinterpret_cast<const char*>(imus.data()), static_cast<std::streamsize>(ni * sizeof(RawImuSample)));
    };

    auto load_session_bin = [](const std::string& path,
                               std::vector<BoardPoseSample>& poses,
                               std::vector<RawImuSample>& imus) -> bool {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) return false;
        uint64_t np = 0, ni = 0;
        if (!ifs.read(reinterpret_cast<char*>(&np), sizeof(np))) return false;
        if (!ifs.read(reinterpret_cast<char*>(&ni), sizeof(ni))) return false;
        if (np == 0 || ni == 0 || np > 100000 || ni > 2000000) return false;
        poses.resize(np);
        imus.resize(ni);
        if (!ifs.read(reinterpret_cast<char*>(poses.data()), static_cast<std::streamsize>(np * sizeof(BoardPoseSample)))) return false;
        if (!ifs.read(reinterpret_cast<char*>(imus.data()), static_cast<std::streamsize>(ni * sizeof(RawImuSample)))) return false;
        return true;
    };

    std::vector<RawImuSample> all_imus;
    std::vector<BoardPoseSample> all_poses;

    if (!replay_session) {
        std::printf("======================================================================\n");
        std::printf("  OpenVINS Camera-IMU Spatial & Temporal Extrinsic Calibrator\n");
        std::printf("======================================================================\n");
        std::printf("  Stereo Intrinsics : %s (baseline = %.2f mm)\n", stereo_yaml.c_str(), stereo_calib.baseline_m * 1000.0);
        std::printf("  Checkerboard      : %dx%d inner corners, %.1f mm square (auto-lock enabled)\n",
                    inner_cols, inner_rows, square_mm);
        std::printf("  Output File       : %s\n", out_yaml.c_str());

        WitMotionImuDriver imu(imu_port, imu_baud);
        if (!imu.start()) {
            std::cerr << "[ERROR] Failed to connect to WitMotion IMU (tried " << imu_port << " and COM3..COM8).\n";
            return 1;
        }
        std::printf("  WitMotion IMU     : Connected on %s @ %d baud (200 Hz)\n", imu.port().c_str(), imu.baud());

        const int eye_w = stereo_calib.width;
        const int eye_h = stereo_calib.height;

        auto try_open_cam = [&](int idx, cv::VideoCapture& out_cap) -> bool {
            cv::VideoCapture c;
#ifdef _WIN32
            bool ok = c.open(idx, cv::CAP_DSHOW);
            if (!ok) ok = c.open(idx);
#else
            bool ok = c.open(idx);
#endif
            if (!ok || !c.isOpened()) return false;
            c.set(cv::CAP_PROP_BUFFERSIZE, 1);
            c.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            c.set(cv::CAP_PROP_FRAME_WIDTH, eye_w * 2);
            c.set(cv::CAP_PROP_FRAME_HEIGHT, eye_h);
            c.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            c.set(cv::CAP_PROP_FPS, 30);
            cv::Mat f;
            for (int w = 0; w < 5; ++w) c.read(f);
            if (f.empty() || f.cols < 2 * f.rows) return false;
            out_cap = std::move(c);
            return true;
        };

        std::vector<int> cam_cands;
        if (cam_explicit) cam_cands.push_back(cam_id);
        for (int idx : {1, 0, 2, 3}) {
            if (std::find(cam_cands.begin(), cam_cands.end(), idx) == cam_cands.end()) cam_cands.push_back(idx);
        }

        cv::VideoCapture cap;
        int opened_cam = -1;
        for (int idx : cam_cands) {
            if (try_open_cam(idx, cap)) { opened_cam = idx; break; }
        }
        if (opened_cam < 0) {
            std::cerr << "[ERROR] Could not open side-by-side USB stereo camera!\n";
            return 1;
        }
        std::printf("  Stereo Camera     : Opened index #%d (%dx%d -> 2x %dx%d)\n",
                    opened_cam, eye_w * 2, eye_h, eye_w, eye_h);
        std::printf("----------------------------------------------------------------------\n");
        std::printf("  HOW TO CALIBRATE (takes ~20 seconds):\n");
        std::printf("  1. Keep the checkerboard completely STILL (flat on desk or monitor).\n");
        std::printf("  2. Hold camera steady ~0.3s at 4 tilts (level, roll left/right, pitch).\n");
        std::printf("  3. Smoothly rotate around Pitch, Yaw, Roll (20~50 deg/s).\n");
        std::printf("  4. Auto-solves when all 4 bars reach 100%%, or press [SPACE]/[S] to solve!\n");
        std::printf("======================================================================\n");
        std::fflush(stdout);

        AsyncCameraDriver cam_driver(std::move(cap), eye_w, eye_h, [&imu]() {
            return imu.now_rel_sec();
        });
        cam_driver.start();

        std::vector<cv::Size> cand_patterns;
        if (cols_explicit || rows_explicit) {
            cand_patterns.emplace_back(inner_cols, inner_rows);
            if (inner_cols >= 5 && inner_rows >= 5) cand_patterns.emplace_back(inner_cols - 1, inner_rows - 1);
        } else {
            cand_patterns = {
                cv::Size(inner_cols, inner_rows),
                cv::Size(12, 9), cv::Size(11, 8), cv::Size(11, 7),
                cv::Size(10, 7), cv::Size(9, 6),  cv::Size(8, 6)
            };
        }
        bool pattern_locked = false;
        cv::Size pattern_size(inner_cols, inner_rows);
        std::vector<cv::Point3f> obj_pts;

        auto rebuild_obj_pts = [&](cv::Size pat) {
            obj_pts.clear();
            const float sq_m = static_cast<float>(square_mm * 1e-3);
            for (int r = 0; r < pat.height; ++r)
                for (int c = 0; c < pat.width; ++c)
                    obj_pts.emplace_back(c * sq_m, r * sq_m, 0.0f);
        };
        rebuild_obj_pts(pattern_size);

        all_imus.reserve(24000);
        all_poses.reserve(1500);

        // Live excitation accumulators
        double accum_pitch_deg = 0.0;
        double accum_yaw_deg   = 0.0;
        double accum_roll_deg  = 0.0;
        constexpr double kTargetAxisDeg = 45.0;
        constexpr int kTargetStaticPoses = 4;

        std::vector<Eigen::Vector3d> captured_static_grav_dirs;
        double still_start_ts = -1.0;
        Eigen::Matrix3d still_ref_R = Eigen::Matrix3d::Identity();

        const char* kWinName = "OpenVINS Camera-IMU Extrinsic Calibrator";
        if (!no_gui) {
            cv::namedWindow(kWinName, cv::WINDOW_NORMAL);
            cv::resizeWindow(kWinName, 1080, 520);
        }

        auto t_start_wall = std::chrono::steady_clock::now();
        auto t_last_log = t_start_wall;
        bool trigger_solve = false;
        bool user_abort = false;

        Eigen::Vector3d latest_w = Eigen::Vector3d::Zero();
        Eigen::Vector3d latest_a(0.0, kGravityMag, 0.0);

        while (true) {
            CameraFramePacket pkt;
            if (!cam_driver.pop_next(pkt, 500)) continue;

            imu.wait_until_ts(pkt.timestamp + 0.008, 12);
            auto new_imus = imu.pop_all();
            for (const auto& m : new_imus) {
                all_imus.push_back(m);
                latest_w = m.wm;
                latest_a = m.am;
            }

            std::vector<cv::Point2f> c0, c1;
            bool ok0 = false, ok1 = false;
            if (!pattern_locked) {
                for (const auto& cp : cand_patterns) {
                    if (detect_corners_canonical(pkt.img0, cp, true, c0)) {
                        pattern_size = cp;
                        pattern_locked = true;
                        rebuild_obj_pts(pattern_size);
                        ok0 = true;
                        std::printf("[CamImuCalib] Locked checkerboard pattern: %dx%d inner corners (%.1f mm)\n",
                                    pattern_size.width, pattern_size.height, square_mm);
                        break;
                    }
                }
            } else {
                ok0 = detect_corners_canonical(pkt.img0, pattern_size, true, c0);
            }

            if (ok0 && !pkt.img1.empty()) {
                ok1 = detect_corners_canonical(pkt.img1, pattern_size, true, c1);
                if (ok1) {
                    cv::Point2f v0 = c0[pattern_size.width - 1] - c0[0];
                    cv::Point2f v1 = c1[pattern_size.width - 1] - c1[0];
                    if (v0.dot(v1) < 0.0f) std::reverse(c1.begin(), c1.end());
                }
            }

            bool pose_valid = false;
            double reproj_px = 0.0;
            if (ok0) {
                Eigen::Matrix3d R_C0toW;
                Eigen::Vector3d p_C0inW;
                if (estimate_board_pose(obj_pts, c0, ok1 ? &c1 : nullptr, stereo_calib, R_C0toW, p_C0inW, reproj_px)) {
                    if (!all_poses.empty()) {
                        const auto& prev = all_poses.back();
                        double dt = pkt.timestamp - prev.timestamp;
                        if (dt > 0.02 && dt < 0.20) {
                            Eigen::Vector3d dth_deg = so3_log(prev.R_C0toW.transpose() * R_C0toW) * (180.0 / M_PI);
                            double rate_dps = dth_deg.norm() / dt;
                            if (rate_dps >= 5.0 && rate_dps <= 135.0) {
                                accum_pitch_deg += std::abs(dth_deg.x());
                                accum_yaw_deg   += std::abs(dth_deg.y());
                                accum_roll_deg  += std::abs(dth_deg.z());
                            }
                        }
                    }

                    // Handheld-friendly static tilt detection (~0.28s pause, measured by IMU 3D gravity vector!)
                    double w_dps = latest_w.norm() * (180.0 / M_PI);
                    if (still_start_ts < 0.0) {
                        still_start_ts = pkt.timestamp;
                        still_ref_R = R_C0toW;
                    } else {
                        double drift_deg = so3_log(still_ref_R.transpose() * R_C0toW).norm() * (180.0 / M_PI);
                        if (drift_deg > 2.4 || w_dps > 9.5) {
                            still_start_ts = pkt.timestamp;
                            still_ref_R = R_C0toW;
                        } else if (pkt.timestamp - still_start_ts >= 0.28 && latest_a.norm() > 5.0) {
                            Eigen::Vector3d g_dir_imu = latest_a.normalized();
                            bool distinct = true;
                            for (const auto& old_g : captured_static_grav_dirs) {
                                double ang = std::acos(std::clamp(old_g.dot(g_dir_imu), -1.0, 1.0)) * (180.0 / M_PI);
                                if (ang < 9.0) { distinct = false; break; }
                            }
                            if (distinct) {
                                captured_static_grav_dirs.push_back(g_dir_imu);
                                std::printf("[CamImuCalib] Captured Static Tilt Pose #%zu/%d!\n",
                                            captured_static_grav_dirs.size(), kTargetStaticPoses);
                            }
                            still_start_ts = pkt.timestamp + 0.35;
                        }
                    }

                    all_poses.push_back(BoardPoseSample{pkt.timestamp, R_C0toW, p_C0inW, ok1, reproj_px});
                    pose_valid = true;
                }
            } else {
                still_start_ts = -1.0;
            }

            double r_pitch = std::min(1.0, accum_pitch_deg / kTargetAxisDeg);
            double r_yaw   = std::min(1.0, accum_yaw_deg / kTargetAxisDeg);
            double r_roll  = std::min(1.0, accum_roll_deg / kTargetAxisDeg);
            double r_stat  = std::min(1.0, static_cast<double>(captured_static_grav_dirs.size()) / kTargetStaticPoses);

            auto now_wall = std::chrono::steady_clock::now();
            double elapsed_s = std::chrono::duration<double>(now_wall - t_start_wall).count();

            if (std::chrono::duration<double>(now_wall - t_last_log).count() >= 1.5) {
                t_last_log = now_wall;
                std::printf("  [%4.1fs] Tracked: %3zu | Pitch:%3.0f%%  Yaw:%3.0f%%  Roll:%3.0f%% | StaticTilts: %zu/%d | IMU: %.0fHz\n",
                            elapsed_s, all_poses.size(),
                            r_pitch * 100.0, r_yaw * 100.0, r_roll * 100.0,
                            captured_static_grav_dirs.size(), kTargetStaticPoses, imu.imu_rate_hz());
                std::fflush(stdout);
            }

            if (r_pitch >= 1.0 && r_yaw >= 1.0 && r_roll >= 1.0 && r_stat >= 1.0 && all_poses.size() >= 60) {
                std::printf("[CamImuCalib] All 3-axis rotations & static tilt targets reached! Solving...\n");
                trigger_solve = true;
            }
            if (max_duration_s > 0.0 && elapsed_s >= max_duration_s) {
                trigger_solve = true;
            }

            if (!no_gui) {
                cv::Mat canvas(480, 1080, CV_8UC3, cv::Scalar(24, 26, 30));
                cv::Mat vis0;
                cv::cvtColor(pkt.img0, vis0, cv::COLOR_GRAY2BGR);
                if (ok0) {
                    cv::drawChessboardCorners(vis0, pattern_size, c0, pose_valid);
                }
                cv::Scalar bdr = pose_valid ? cv::Scalar(60, 220, 90) : cv::Scalar(60, 70, 220);
                cv::rectangle(vis0, cv::Rect(2, 2, vis0.cols - 4, vis0.rows - 4), bdr, 3);
                vis0.copyTo(canvas(cv::Rect(0, 0, std::min(640, vis0.cols), std::min(480, vis0.rows))));

                int px = 658;
                cv::putText(canvas, "Camera-IMU Extrinsic Calib", cv::Point(px, 34),
                            cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(90, 220, 255), 2, cv::LINE_AA);

                char st_line[128];
                std::snprintf(st_line, sizeof(st_line), "Board: %s  |  Frames: %zu  |  IMU: %.0fHz",
                              pose_valid ? (ok1 ? "STEREO LOCK" : "LEFT LOCK") : "LOST",
                              all_poses.size(), imu.imu_rate_hz());
                cv::putText(canvas, st_line, cv::Point(px, 66),
                            cv::FONT_HERSHEY_SIMPLEX, 0.48,
                            pose_valid ? cv::Scalar(90, 240, 120) : cv::Scalar(110, 120, 250), 1, cv::LINE_AA);

                draw_progress_bar(canvas, px,  92, 396, 30, r_pitch, "1. Pitch (Nod Up / Down)", cv::Scalar(60, 175, 85));
                draw_progress_bar(canvas, px, 134, 396, 30, r_yaw,   "2. Yaw   (Turn Left / Right)", cv::Scalar(200, 150, 50));
                draw_progress_bar(canvas, px, 176, 396, 30, r_roll,  "3. Roll  (Tilt CW / CCW)", cv::Scalar(180, 95, 200));

                char stat_lbl[96];
                std::snprintf(stat_lbl, sizeof(stat_lbl), "4. Static Holds (%zu/%d poses)",
                              captured_static_grav_dirs.size(), kTargetStaticPoses);
                draw_progress_bar(canvas, px, 218, 396, 30, r_stat, stat_lbl, cv::Scalar(60, 190, 220));

                cv::putText(canvas, "Instructions:", cv::Point(px, 282),
                            cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(220, 220, 230), 1, cv::LINE_AA);
                cv::putText(canvas, "- Keep checkerboard completely STILL", cv::Point(px, 308),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(185, 190, 200), 1, cv::LINE_AA);
                cv::putText(canvas, "- Pause ~0.3s at 4 tilts (Roll/Pitch)", cv::Point(px, 332),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(185, 190, 200), 1, cv::LINE_AA);
                cv::putText(canvas, "- Smoothly rotate Pitch / Yaw / Roll", cv::Point(px, 356),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(185, 190, 200), 1, cv::LINE_AA);
                cv::putText(canvas, "  (moderate speed: 20~50 deg/s)", cv::Point(px, 378),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(185, 190, 200), 1, cv::LINE_AA);

                cv::putText(canvas, "[SPACE / S] Solve Now    [Q / ESC] Cancel", cv::Point(px, 445),
                            cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(120, 230, 255), 1, cv::LINE_AA);

                cv::imshow(kWinName, canvas);
                int key = cv::waitKey(1) & 0xFF;
                if (key == 'q' || key == 'Q' || key == 27) { user_abort = true; break; }
                if (key == ' ' || key == 's' || key == 'S' || key == 13) { trigger_solve = true; }
            }

#ifdef _WIN32
            while (_kbhit()) {
                int ch = _getch();
                if (ch == 'q' || ch == 'Q' || ch == 27) { user_abort = true; break; }
                if (ch == ' ' || ch == 's' || ch == 'S' || ch == '\r' || ch == '\n') { trigger_solve = true; }
            }
#endif
            if (user_abort) break;
            if (trigger_solve) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                auto tail = imu.pop_all();
                for (const auto& m : tail) all_imus.push_back(m);
                break;
            }
        }

        cam_driver.stop();
        imu.stop();
        if (!no_gui) cv::destroyAllWindows();

        if (user_abort) {
            std::printf("\n[CamImuCalib] Calibration cancelled by user.\n");
            return 0;
        }
        save_session_bin(session_bin, all_poses, all_imus);
    } else {
        if (!load_session_bin(session_bin, all_poses, all_imus)) {
            std::cerr << "[ERROR] Could not load saved session from: " << session_bin << "\n";
            return 1;
        }
        std::printf("[CamImuCalib] Replaying saved session from %s (%zu poses, %zu IMU samples)...\n",
                    session_bin.c_str(), all_poses.size(), all_imus.size());
    }

    std::printf("\n[CamImuCalib] Optimizing spatial & temporal extrinsics (%zu board frames, %zu IMU samples)...\n",
                all_poses.size(), all_imus.size());
    std::fflush(stdout);

    Eigen::Vector3d p_C0inI_prior(-0.5 * stereo_calib.baseline_m, 0.010, -0.025);
    CamImuCalibResult res = solve_camera_imu_extrinsics(all_poses, all_imus, p_C0inI_prior);
    if (!res.success) {
        std::cerr << "\n[ERROR] Extrinsic calibration failed: " << res.message << "\n";
        return 1;
    }

    if (!save_cam_imu_yaml(out_yaml, res, static_cast<int>(all_poses.size()))) {
        std::cerr << "\n[ERROR] Could not write output file: " << out_yaml << "\n";
        return 1;
    }

    Eigen::Matrix3d R_nom;
    R_nom << 1.0,  0.0,  0.0,
             0.0, -1.0,  0.0,
             0.0,  0.0, -1.0;
    Eigen::Vector3d delta_rpy = rot_to_rpy_deg(res.R_C0toI * R_nom.transpose());

    std::printf("\n======================================================================\n");
    std::printf("  CAMERA-IMU EXTRINSIC CALIBRATION COMPLETE!\n");
    std::printf("======================================================================\n");
    std::printf("  Saved to             : %s\n", out_yaml.c_str());
    std::printf("  Valid Board Frames   : %zu  (Rot Pairs: %d, Static Poses: %d, Triplets: %d)\n",
                all_poses.size(), res.num_rot_pairs, res.num_static_windows, res.num_dyn_triplets);
    std::printf("  Rotation Fit RMSE    : %.3f deg\n", res.rot_rmse_deg);
    if (res.num_static_windows > 0) {
        std::printf("  Static Gravity RMSE  : %.4f m/s^2\n", res.grav_rmse_mps2);
    }
    std::printf("  Dynamic Preint RMSE  : %.4f m/s^2\n", res.dyn_rmse_mps2);
    std::printf("  Time Offset (dt)     : %+.3f ms  (t_imu = t_cam + %.6f s)\n",
                res.calib_camimu_dt * 1000.0, res.calib_camimu_dt);
    std::printf("  Mount Tilt vs Nominal: [%+.2f, %+.2f, %+.2f] deg\n",
                delta_rpy.x(), delta_rpy.y(), delta_rpy.z());
    std::printf("  Lever Arm p_C0inI    : [%+.4f, %+.4f, %+.4f] m\n",
                res.p_C0inI.x(), res.p_C0inI.y(), res.p_C0inI.z());
    std::printf("  R_C0toI              :\n");
    for (int r = 0; r < 3; ++r) {
        std::printf("    [ %+10.6f, %+10.6f, %+10.6f ]\n",
                    res.R_C0toI(r, 0), res.R_C0toI(r, 1), res.R_C0toI(r, 2));
    }
    std::printf("======================================================================\n");
    std::printf("  run_openvins_win.exe will now load %s automatically!\n", out_yaml.c_str());
    return 0;
}
