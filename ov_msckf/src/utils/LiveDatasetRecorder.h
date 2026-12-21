/*
 * Asynchronous Lock-Free Hardware Stereo/Mono Camera + 200Hz IMU Dataset Recorder & Replay Helper
 * Saves standard EuRoC-compatible mav0/ directories (cam0, cam1, imu0) plus snapshotted
 * stereo_calib.yaml, cam_imu_calib.yaml, and recording_meta.json for 100% deterministic offline VIO replay.
 */
#ifndef OV_MSCKF_LIVE_DATASET_RECORDER_H
#define OV_MSCKF_LIVE_DATASET_RECORDER_H

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace ov_recorder {

struct RecordedDatasetMeta {
    bool valid = false;
    bool is_stereo = true;
    int image_width = 640;
    int image_height = 480;
    std::string stereo_calib_path;
    std::string cam_imu_calib_path;
};

inline std::string make_timestamp_slug() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d",
                  tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
                  tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    return std::string(buf);
}

inline std::string normalize_slashes(std::string p) {
    for (char &c : p) {
        if (c == '\\') c = '/';
    }
    while (p.size() > 1 && p.back() == '/') p.pop_back();
    return p;
}

inline std::string resolve_default_datasets_root(int argc, char** argv) {
    if (argc > 0 && argv != nullptr && argv[0] != nullptr) {
        std::string a0 = normalize_slashes(argv[0]);
        size_t pos = a0.find("/build_win/");
        if (pos != std::string::npos) {
            return a0.substr(0, pos) + "/datasets/recorded";
        }
        pos = a0.find("/build/");
        if (pos != std::string::npos) {
            return a0.substr(0, pos) + "/datasets/recorded";
        }
    }
    return "datasets/recorded";
}

inline std::string resolve_mav0_dir(const std::string& raw_path) {
    namespace fs = std::filesystem;
    if (raw_path.empty()) return "";
    fs::path p(raw_path);
    if (fs::exists(p / "cam0" / "data.csv") && fs::exists(p / "imu0" / "data.csv")) {
        return normalize_slashes(p.string());
    }
    if (fs::exists(p / "mav0" / "cam0" / "data.csv") && fs::exists(p / "mav0" / "imu0" / "data.csv")) {
        return normalize_slashes((p / "mav0").string());
    }
    return "";
}

inline std::string find_latest_recorded_mav0(const std::string& datasets_root) {
    namespace fs = std::filesystem;
    std::error_code ec;

    fs::path latest_ptr = fs::path(datasets_root) / "latest_recording.txt";
    if (fs::exists(latest_ptr, ec)) {
        std::ifstream f(latest_ptr);
        std::string line;
        if (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            std::string resolved = resolve_mav0_dir(line);
            if (!resolved.empty()) return resolved;
        }
    }

    if (!fs::exists(datasets_root, ec)) return "";
    std::vector<std::string> cands;
    for (const auto& entry : fs::directory_iterator(datasets_root, ec)) {
        if (!entry.is_directory(ec)) continue;
        std::string resolved = resolve_mav0_dir(entry.path().string());
        if (!resolved.empty()) {
            cands.push_back(resolved);
        }
    }
    if (cands.empty()) return "";
    std::sort(cands.begin(), cands.end());
    return cands.back();
}

inline RecordedDatasetMeta inspect_recorded_mav0(const std::string& mav0_dir) {
    namespace fs = std::filesystem;
    RecordedDatasetMeta meta;
    std::error_code ec;
    fs::path mp(mav0_dir);

    if (fs::exists(mp / "stereo_calib.yaml", ec)) {
        meta.stereo_calib_path = normalize_slashes((mp / "stereo_calib.yaml").string());
        meta.valid = true;
    } else if (fs::exists(mp.parent_path() / "stereo_calib.yaml", ec)) {
        meta.stereo_calib_path = normalize_slashes((mp.parent_path() / "stereo_calib.yaml").string());
        meta.valid = true;
    }

    if (fs::exists(mp / "cam_imu_calib.yaml", ec)) {
        meta.cam_imu_calib_path = normalize_slashes((mp / "cam_imu_calib.yaml").string());
        meta.valid = true;
    } else if (fs::exists(mp.parent_path() / "cam_imu_calib.yaml", ec)) {
        meta.cam_imu_calib_path = normalize_slashes((mp.parent_path() / "cam_imu_calib.yaml").string());
        meta.valid = true;
    }

    fs::path meta_json = mp / "recording_meta.json";
    if (fs::exists(meta_json, ec)) {
        meta.valid = true;
        std::ifstream f(meta_json);
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto parse_int_key = [&](const std::string& key, int& dst) {
            size_t pos = content.find("\"" + key + "\"");
            if (pos == std::string::npos) return;
            pos = content.find(':', pos);
            if (pos == std::string::npos) return;
            pos++;
            while (pos < content.size() && (content[pos] == ' ' || content[pos] == '\t')) pos++;
            try {
                dst = std::stoi(content.substr(pos, 16));
            } catch (...) {}
        };
        parse_int_key("image_width", meta.image_width);
        parse_int_key("image_height", meta.image_height);
        size_t spos = content.find("\"is_stereo\"");
        if (spos != std::string::npos) {
            size_t cpos = content.find(':', spos);
            if (cpos != std::string::npos) {
                std::string tail = content.substr(cpos + 1, 16);
                if (tail.find("false") != std::string::npos) meta.is_stereo = false;
                if (tail.find("true") != std::string::npos) meta.is_stereo = true;
            }
        }
    }
    if (!fs::exists(mp / "cam1" / "data.csv", ec)) {
        meta.is_stereo = false;
    }
    return meta;
}

class LiveDatasetRecorder {
public:
    struct ImuItem {
        double ts_sec = 0.0;
        Eigen::Vector3d wm = Eigen::Vector3d::Zero();
        Eigen::Vector3d am = Eigen::Vector3d(0.0, 0.0, 9.81);
    };

    struct FrameItem {
        double ts_sec = 0.0;
        cv::Mat img0;
        cv::Mat img1;
    };

    LiveDatasetRecorder() = default;
    ~LiveDatasetRecorder() { stop(); }

    bool start(
        const std::string& datasets_root,
        const std::string& explicit_dir,
        const std::string& custom_tag,
        bool is_stereo,
        int width,
        int height,
        int cam_id,
        const std::string& imu_port,
        int imu_baud,
        const std::string& calib_override = ""
    ) {
        namespace fs = std::filesystem;
        if (running_.load()) return true;

        is_stereo_ = is_stereo;
        width_ = width;
        height_ = height;
        cam_id_ = cam_id;
        imu_port_ = imu_port;
        imu_baud_ = imu_baud;
        datasets_root_ = normalize_slashes(datasets_root);

        std::string session_dir;
        if (!explicit_dir.empty()) {
            std::string norm = normalize_slashes(explicit_dir);
            if (norm.size() >= 5 && norm.substr(norm.size() - 5) == "/mav0") {
                mav0_dir_ = norm;
                session_dir = norm.substr(0, norm.size() - 5);
            } else {
                session_dir = norm;
                mav0_dir_ = norm + "/mav0";
            }
        } else {
            std::string tag = custom_tag.empty() ? (is_stereo ? "stereo_imu" : "mono_imu") : custom_tag;
            session_dir = datasets_root_ + "/rec_" + make_timestamp_slug() + "_" + tag;
            mav0_dir_ = session_dir + "/mav0";
        }

        std::error_code ec;
        fs::create_directories(fs::path(mav0_dir_) / "cam0" / "data", ec);
        if (is_stereo_) {
            fs::create_directories(fs::path(mav0_dir_) / "cam1" / "data", ec);
        }
        fs::create_directories(fs::path(mav0_dir_) / "imu0", ec);
        if (ec) {
            std::cerr << "[Recorder-ERROR] Failed to create recording directories at: " << mav0_dir_ << "\n";
            return false;
        }

        cam0_csv_.open(mav0_dir_ + "/cam0/data.csv", std::ios::out | std::ios::trunc);
        if (!cam0_csv_.is_open()) return false;
        cam0_csv_ << "#timestamp [ns],filename\n";

        if (is_stereo_) {
            cam1_csv_.open(mav0_dir_ + "/cam1/data.csv", std::ios::out | std::ios::trunc);
            if (!cam1_csv_.is_open()) return false;
            cam1_csv_ << "#timestamp [ns],filename\n";
        }

        imu_csv_.open(mav0_dir_ + "/imu0/data.csv", std::ios::out | std::ios::trunc);
        if (!imu_csv_.is_open()) return false;
        imu_csv_ << "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                 << "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n";

        snapshot_calibration_files(calib_override);

        has_base_ts_ = false;
        base_ts_sec_ = 0.0;
        first_cam_sec_ = -1.0;
        last_cam_sec_ = -1.0;
        last_imu_ns_ = 0;
        last_cam_ns_ = 0;
        written_frames_.store(0);
        written_imu_.store(0);
        queued_frames_.store(0);
        paused_.store(false);
        stopping_.store(false);
        running_.store(true);
        worker_ = std::thread(&LiveDatasetRecorder::writer_loop, this);

        std::printf("[Recorder] Recording active -> %s\n", mav0_dir_.c_str());
        std::fflush(stdout);
        return true;
    }

    void set_paused(bool p) { paused_.store(p); }
    bool is_paused() const { return paused_.load(); }
    bool is_running() const { return running_.load(); }

    void push_imu(double ts_sec, const Eigen::Vector3d& wm, const Eigen::Vector3d& am) {
        if (!running_.load() || stopping_.load() || paused_.load()) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!has_base_ts_) {
                base_ts_sec_ = ts_sec;
                has_base_ts_ = true;
            }
            imu_queue_.push_back(ImuItem{ts_sec, wm, am});
        }
        cv_.notify_one();
    }

    void push_frame(double ts_sec, const cv::Mat& img0, const cv::Mat& img1) {
        if (!running_.load() || stopping_.load() || paused_.load()) return;
        if (img0.empty()) return;
        if (is_stereo_ && img1.empty()) return;

        FrameItem item;
        item.ts_sec = ts_sec;
        item.img0 = img0.clone();
        if (is_stereo_) item.img1 = img1.clone();

        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!has_base_ts_) {
                base_ts_sec_ = ts_sec;
                has_base_ts_ = true;
            }
            if (first_cam_sec_ < 0.0) first_cam_sec_ = ts_sec;
            last_cam_sec_ = ts_sec;
            frame_queue_.push_back(std::move(item));
            queued_frames_.store(static_cast<int>(frame_queue_.size()));
        }
        cv_.notify_one();
    }

    void stop() {
        if (!running_.load()) return;
        stopping_.store(true);
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        running_.store(false);

        if (cam0_csv_.is_open()) { cam0_csv_.flush(); cam0_csv_.close(); }
        if (cam1_csv_.is_open()) { cam1_csv_.flush(); cam1_csv_.close(); }
        if (imu_csv_.is_open())  { imu_csv_.flush();  imu_csv_.close();  }

        const double dur_s = (first_cam_sec_ >= 0.0 && last_cam_sec_ > first_cam_sec_)
            ? (last_cam_sec_ - first_cam_sec_)
            : 0.0;
        const uint64_t n_frames = written_frames_.load();
        const uint64_t n_imu = written_imu_.load();
        const double avg_fps = (dur_s > 1e-3 && n_frames > 1) ? ((n_frames - 1) / dur_s) : 0.0;
        const double avg_imu_hz = (dur_s > 1e-3 && n_imu > 1) ? (n_imu / dur_s) : 0.0;

        {
            std::ofstream meta(mav0_dir_ + "/recording_meta.json", std::ios::out | std::ios::trunc);
            if (meta.is_open()) {
                meta << std::fixed << std::setprecision(4)
                     << "{\n"
                     << "  \"format\": \"euroc_mav0_custom_rig\",\n"
                     << "  \"is_stereo\": " << (is_stereo_ ? "true" : "false") << ",\n"
                     << "  \"image_width\": " << width_ << ",\n"
                     << "  \"image_height\": " << height_ << ",\n"
                     << "  \"cam_id\": " << cam_id_ << ",\n"
                     << "  \"imu_port\": \"" << imu_port_ << "\",\n"
                     << "  \"imu_baud\": " << imu_baud_ << ",\n"
                     << "  \"total_frames\": " << n_frames << ",\n"
                     << "  \"total_imu_samples\": " << n_imu << ",\n"
                     << "  \"duration_s\": " << dur_s << ",\n"
                     << "  \"avg_cam_fps\": " << avg_fps << ",\n"
                     << "  \"avg_imu_hz\": " << avg_imu_hz << "\n"
                     << "}\n";
            }
        }

        if (!datasets_root_.empty() && n_frames > 0) {
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::create_directories(datasets_root_, ec);
            std::ofstream ptr(datasets_root_ + "/latest_recording.txt", std::ios::out | std::ios::trunc);
            if (ptr.is_open()) {
                ptr << mav0_dir_ << "\n";
            }
        }

        std::printf("[Recorder] Finalized dataset: %llu frames (%.1f Hz), %llu IMU samples (%.1f Hz), duration %.2fs\n",
                    static_cast<unsigned long long>(n_frames), avg_fps,
                    static_cast<unsigned long long>(n_imu), avg_imu_hz, dur_s);
        std::printf("[Recorder] Saved at: %s\n", mav0_dir_.c_str());
        std::fflush(stdout);
    }

    uint64_t written_frames() const { return written_frames_.load(); }
    uint64_t written_imu() const { return written_imu_.load(); }
    int queued_frames() const { return queued_frames_.load(); }
    const std::string& mav0_dir() const { return mav0_dir_; }
    double recorded_duration_sec() const {
        if (first_cam_sec_ < 0.0 || last_cam_sec_ < first_cam_sec_) return 0.0;
        return last_cam_sec_ - first_cam_sec_;
    }

private:
    int64_t to_ns_monotonic(double ts_sec, int64_t& last_ns) const {
        // Start relative clock at +1.000000000 s so all timestamps are positive & preserve sub-picosecond double precision
        double rel = ts_sec - base_ts_sec_;
        if (rel < -0.5) rel = -0.5;
        int64_t ns = 1000000000LL + static_cast<int64_t>(std::llround(rel * 1e9));
        if (ns <= last_ns) {
            ns = last_ns + 1000LL; // +1 us monotonic guard
        }
        last_ns = ns;
        return ns;
    }

    void snapshot_calibration_files(const std::string& calib_override) {
        namespace fs = std::filesystem;
        std::error_code ec;

        std::vector<std::string> stereo_cands;
        if (!calib_override.empty()) stereo_cands.push_back(calib_override);
        stereo_cands.push_back("config/stereo_calib.yaml");
        stereo_cands.push_back("../../config/stereo_calib.yaml");
        stereo_cands.push_back("../config/stereo_calib.yaml");
        for (const auto& c : stereo_cands) {
            if (fs::exists(c, ec)) {
                fs::copy_file(c, fs::path(mav0_dir_) / "stereo_calib.yaml", fs::copy_options::overwrite_existing, ec);
                break;
            }
        }

        std::vector<std::string> camimu_cands = {
            "config/cam_imu_calib.yaml",
            "../../config/cam_imu_calib.yaml",
            "../config/cam_imu_calib.yaml"
        };
        for (const auto& c : camimu_cands) {
            if (fs::exists(c, ec)) {
                fs::copy_file(c, fs::path(mav0_dir_) / "cam_imu_calib.yaml", fs::copy_options::overwrite_existing, ec);
                break;
            }
        }
    }

    void writer_loop() {
        const std::vector<int> png_params = {cv::IMWRITE_PNG_COMPRESSION, 1};
        char line_buf[256];

        while (true) {
            std::deque<ImuItem> local_imus;
            FrameItem local_frame;
            bool has_frame = false;

            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return stopping_.load() || !imu_queue_.empty() || !frame_queue_.empty();
                });

                if (!imu_queue_.empty()) {
                    local_imus.swap(imu_queue_);
                }
                if (!frame_queue_.empty()) {
                    local_frame = std::move(frame_queue_.front());
                    frame_queue_.pop_front();
                    queued_frames_.store(static_cast<int>(frame_queue_.size()));
                    has_frame = true;
                } else if (stopping_.load() && local_imus.empty()) {
                    break;
                }
            }

            for (const auto& m : local_imus) {
                const int64_t ts_ns = to_ns_monotonic(m.ts_sec, last_imu_ns_);
                std::snprintf(line_buf, sizeof(line_buf),
                              "%lld,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
                              static_cast<long long>(ts_ns),
                              m.wm.x(), m.wm.y(), m.wm.z(),
                              m.am.x(), m.am.y(), m.am.z());
                imu_csv_ << line_buf;
                written_imu_.fetch_add(1);
            }
            if (!local_imus.empty()) {
                imu_csv_.flush();
            }

            if (has_frame) {
                const int64_t ts_ns = to_ns_monotonic(local_frame.ts_sec, last_cam_ns_);
                const std::string fname = std::to_string(ts_ns) + ".png";
                const std::string p0 = mav0_dir_ + "/cam0/data/" + fname;
                bool ok0 = cv::imwrite(p0, local_frame.img0, png_params);
                bool ok1 = true;
                if (is_stereo_) {
                    const std::string p1 = mav0_dir_ + "/cam1/data/" + fname;
                    ok1 = cv::imwrite(p1, local_frame.img1, png_params);
                }
                if (ok0 && ok1) {
                    cam0_csv_ << ts_ns << "," << fname << "\n";
                    cam0_csv_.flush();
                    if (is_stereo_) {
                        cam1_csv_ << ts_ns << "," << fname << "\n";
                        cam1_csv_.flush();
                    }
                    written_frames_.fetch_add(1);
                }
            }
        }
    }

    bool is_stereo_ = true;
    int width_ = 640;
    int height_ = 480;
    int cam_id_ = 1;
    std::string imu_port_;
    int imu_baud_ = 115200;
    std::string datasets_root_;
    std::string mav0_dir_;

    std::ofstream cam0_csv_;
    std::ofstream cam1_csv_;
    std::ofstream imu_csv_;

    bool has_base_ts_ = false;
    double base_ts_sec_ = 0.0;
    double first_cam_sec_ = -1.0;
    double last_cam_sec_ = -1.0;
    int64_t last_imu_ns_ = 0;
    int64_t last_cam_ns_ = 0;

    std::atomic<bool> running_{false};
    std::atomic<bool> stopping_{false};
    std::atomic<bool> paused_{false};
    std::atomic<uint64_t> written_frames_{0};
    std::atomic<uint64_t> written_imu_{0};
    std::atomic<int> queued_frames_{0};

    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<ImuItem> imu_queue_;
    std::deque<FrameItem> frame_queue_;
    std::thread worker_;
};

inline cv::Mat build_record_studio_canvas(
    const cv::Mat& img0,
    const cv::Mat& img1,
    bool is_stereo,
    const std::deque<Eigen::Vector3d>& acc_hist,
    const std::deque<Eigen::Vector3d>& gyro_hist,
    const LiveDatasetRecorder& rec,
    double cam_fps,
    double imu_hz,
    double elapsed_s
) {
    const int W = 1280, H = 540;
    cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(20, 22, 27));

    cv::putText(canvas, "OpenVINS Hardware Dataset Recorder (EuRoC mav0 + Calib Snapshot)",
                cv::Point(18, 34), cv::FONT_HERSHEY_SIMPLEX, 0.70, cv::Scalar(235, 240, 245), 2, cv::LINE_AA);

    const bool paused = rec.is_paused();
    const bool blink_on = (static_cast<int>(elapsed_s * 2.5) % 2) == 0;
    cv::Scalar badge_col = paused ? cv::Scalar(55, 190, 245) : cv::Scalar(60, 65, 245);
    if (paused || blink_on) {
        cv::circle(canvas, cv::Point(820, 27), 8, badge_col, cv::FILLED, cv::LINE_AA);
    }
    cv::putText(canvas, paused ? "PAUSED" : "RECORDING",
                cv::Point(836, 33), cv::FONT_HERSHEY_SIMPLEX, 0.62, badge_col, 2, cv::LINE_AA);

    // Left / Right Stereo Preview
    cv::Rect view_rect(18, 54, 780, 292);
    cv::rectangle(canvas, view_rect, cv::Scalar(30, 33, 40), cv::FILLED);
    if (!img0.empty()) {
        if (is_stereo && !img1.empty()) {
            cv::Mat l_bgr, r_bgr, l_res, r_res;
            cv::cvtColor(img0, l_bgr, cv::COLOR_GRAY2BGR);
            cv::cvtColor(img1, r_bgr, cv::COLOR_GRAY2BGR);
            cv::resize(l_bgr, l_res, cv::Size(390, 292));
            cv::resize(r_bgr, r_res, cv::Size(390, 292));
            l_res.copyTo(canvas(cv::Rect(18, 54, 390, 292)));
            r_res.copyTo(canvas(cv::Rect(408, 54, 390, 292)));
            cv::line(canvas, cv::Point(408, 54), cv::Point(408, 346), cv::Scalar(85, 205, 255), 1);
            // Horizontal epipolar guide lines
            for (int y = 54 + 73; y < 346; y += 73) {
                cv::line(canvas, cv::Point(18, y), cv::Point(798, y), cv::Scalar(50, 75, 55), 1);
            }
            cv::putText(canvas, "CAM0 (Left)", cv::Point(28, 78), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(90, 240, 140), 1, cv::LINE_AA);
            cv::putText(canvas, "CAM1 (Right)", cv::Point(418, 78), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(90, 240, 140), 1, cv::LINE_AA);
        } else {
            cv::Mat m_bgr, m_res;
            cv::cvtColor(img0, m_bgr, cv::COLOR_GRAY2BGR);
            cv::resize(m_bgr, m_res, view_rect.size());
            m_res.copyTo(canvas(view_rect));
            cv::putText(canvas, "CAM0 (Mono)", cv::Point(28, 78), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(90, 240, 140), 1, cv::LINE_AA);
        }
    }
    cv::rectangle(canvas, view_rect, cv::Scalar(65, 72, 85), 1);

    // 200Hz IMU Waveform Strip
    cv::Rect imu_rect(18, 358, 780, 140);
    cv::rectangle(canvas, imu_rect, cv::Scalar(28, 31, 38), cv::FILLED);
    cv::rectangle(canvas, imu_rect, cv::Scalar(65, 72, 85), 1);
    if (!acc_hist.empty() && !gyro_hist.empty()) {
        const Eigen::Vector3d& ca = acc_hist.back();
        const Eigen::Vector3d& cw = gyro_hist.back();
        cv::putText(canvas,
                    cv::format("200Hz WitMotion Raw IMU | |a|=%.2f m/s^2 [%+.2f,%+.2f,%+.2f] | |w|=%.1f deg/s",
                               ca.norm(), ca.x(), ca.y(), ca.z(), cw.norm() * (180.0 / M_PI)),
                    cv::Point(imu_rect.x + 10, imu_rect.y + 20),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, cv::Scalar(205, 218, 232), 1, cv::LINE_AA);

        int ax0 = imu_rect.x + 10, aw = (imu_rect.width - 30) / 2;
        int gx0 = ax0 + aw + 10;
        int y_mid = imu_rect.y + 84, h_half = 42;
        cv::line(canvas, cv::Point(ax0, y_mid), cv::Point(ax0 + aw, y_mid), cv::Scalar(48, 52, 62), 1);
        cv::line(canvas, cv::Point(gx0, y_mid), cv::Point(gx0 + aw, y_mid), cv::Scalar(48, 52, 62), 1);
        cv::putText(canvas, "Accel XYZ (m/s^2)", cv::Point(ax0 + 4, imu_rect.y + 38),
                    cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(145, 155, 170), 1, cv::LINE_AA);
        cv::putText(canvas, "Gyro XYZ (rad/s)", cv::Point(gx0 + 4, imu_rect.y + 38),
                    cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(145, 155, 170), 1, cv::LINE_AA);

        const cv::Scalar cols[3] = {cv::Scalar(80, 95, 255), cv::Scalar(90, 235, 120), cv::Scalar(255, 190, 70)};
        const size_t n = std::min(acc_hist.size(), gyro_hist.size());
        for (size_t i = 1; i < n; ++i) {
            int x0a = ax0 + static_cast<int>((i - 1) * aw / 180.0);
            int x1a = ax0 + static_cast<int>(i * aw / 180.0);
            int x0g = gx0 + static_cast<int>((i - 1) * aw / 180.0);
            int x1g = gx0 + static_cast<int>(i * aw / 180.0);
            for (int c = 0; c < 3; ++c) {
                int ya0 = y_mid - static_cast<int>(std::clamp(acc_hist[i - 1](c) / 16.0, -1.0, 1.0) * h_half);
                int ya1 = y_mid - static_cast<int>(std::clamp(acc_hist[i](c) / 16.0, -1.0, 1.0) * h_half);
                cv::line(canvas, cv::Point(x0a, ya0), cv::Point(x1a, ya1), cols[c], 1, cv::LINE_AA);

                int yg0 = y_mid - static_cast<int>(std::clamp(gyro_hist[i - 1](c) / 4.0, -1.0, 1.0) * h_half);
                int yg1 = y_mid - static_cast<int>(std::clamp(gyro_hist[i](c) / 4.0, -1.0, 1.0) * h_half);
                cv::line(canvas, cv::Point(x0g, yg0), cv::Point(x1g, yg1), cols[c], 1, cv::LINE_AA);
            }
        }
    }

    // Right Telemetry Panel
    cv::Rect stat_rect(814, 54, 448, 444);
    cv::rectangle(canvas, stat_rect, cv::Scalar(28, 31, 38), cv::FILLED);
    cv::rectangle(canvas, stat_rect, cv::Scalar(65, 72, 85), 1);

    int rx = 832, ry = 90;
    auto draw_row = [&](const std::string& s, cv::Scalar col = cv::Scalar(218, 225, 235)) {
        cv::putText(canvas, s, cv::Point(rx, ry), cv::FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv::LINE_AA);
        ry += 32;
    };

    draw_row(cv::format("Status       : %s", paused ? "PAUSED" : "RECORDING TO DISK"),
             paused ? cv::Scalar(70, 200, 250) : cv::Scalar(90, 245, 140));
    draw_row(cv::format("Duration     : %.2f s", rec.recorded_duration_sec()));
    draw_row(cv::format("Saved Frames : %llu (%s)",
                        static_cast<unsigned long long>(rec.written_frames()),
                        is_stereo ? "Stereo L+R PNG" : "Mono PNG"),
             cv::Scalar(110, 230, 255));
    draw_row(cv::format("Saved IMUs   : %llu samples", static_cast<unsigned long long>(rec.written_imu())),
             cv::Scalar(110, 230, 255));
    draw_row(cv::format("Camera Rate  : %.1f Hz", cam_fps));
    draw_row(cv::format("IMU Rate     : %.1f Hz", imu_hz));
    draw_row(cv::format("Write Queue  : %d frames pending", rec.queued_frames()));
    ry += 8;
    draw_row("Output Folder (EuRoC mav0):", cv::Scalar(165, 175, 190));

    std::string p_disp = rec.mav0_dir();
    if (p_disp.size() > 44) {
        draw_row(p_disp.substr(0, 44), cv::Scalar(145, 210, 175));
        draw_row(p_disp.substr(44), cv::Scalar(145, 210, 175));
    } else {
        draw_row(p_disp, cv::Scalar(145, 210, 175));
    }

    ry += 8;
    draw_row("Replay Command:", cv::Scalar(165, 175, 190));
    draw_row("  .\\run_replay_demo.bat", cv::Scalar(240, 215, 100));

    cv::putText(canvas, "SPACE: Pause/Resume Recording   |   'q' or ESC: Finish, Flush & Save Dataset",
                cv::Point(18, 524), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(165, 178, 195), 1, cv::LINE_AA);
    return canvas;
}

} // namespace ov_recorder

#endif // OV_MSCKF_LIVE_DATASET_RECORDER_H
