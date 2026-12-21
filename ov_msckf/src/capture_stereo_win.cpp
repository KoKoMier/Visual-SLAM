/*
 * Step 1: Dedicated Side-by-Side Stereo Camera Photo Capture Tool for Checkerboard Calibration
 * Opens live stereo preview with real-time 12x9 corner verification and saves left_XX.png / right_XX.png.
 * Accepts SPACE / S / A / D / Q from BOTH the OpenCV window AND the PowerShell console!
 *
 * Usage:
 *   capture_stereo_win.exe [--cam 1] [--cols 11] [--rows 8] [--append] [--auto]
 */

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <conio.h>
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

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

void clear_old_pairs(const std::string& calib_dir) {
    for (int idx = 1; idx <= 300; ++idx) {
        char f0[512], f1[512];
        std::snprintf(f0, sizeof(f0), "%s/left_%02d.png", calib_dir.c_str(), idx);
        std::snprintf(f1, sizeof(f1), "%s/right_%02d.png", calib_dir.c_str(), idx);
        std::remove(f0);
        std::remove(f1);
    }
}

double mean_corner_dist(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) sum += cv::norm(a[i] - b[i]);
    return sum / static_cast<double>(a.size());
}

double board_diag_px(const std::vector<cv::Point2f>& c) {
    if (c.size() < 2) return 0.0;
    float min_x = c[0].x, max_x = c[0].x, min_y = c[0].y, max_y = c[0].y;
    for (const auto& pt : c) {
        min_x = std::min(min_x, pt.x); max_x = std::max(max_x, pt.x);
        min_y = std::min(min_y, pt.y); max_y = std::max(max_y, pt.y);
    }
    return std::hypot(max_x - min_x, max_y - min_y);
}

bool detect_stereo_chessboard(const cv::Mat& gray0, const cv::Mat& gray1,
                              cv::Size pattern_size,
                              bool fast_only,
                              std::vector<cv::Point2f>& c0,
                              std::vector<cv::Point2f>& c1,
                              bool& ok0_out, bool& ok1_out) {
    int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
    if (fast_only) flags |= cv::CALIB_CB_FAST_CHECK;

    ok0_out = cv::findChessboardCorners(gray0, pattern_size, c0, flags);
    if (!ok0_out && !fast_only) {
        ok0_out = cv::findChessboardCornersSB(gray0, pattern_size, c0, 0);
    }
    ok1_out = cv::findChessboardCorners(gray1, pattern_size, c1, flags);
    if (!ok1_out && !fast_only) {
        ok1_out = cv::findChessboardCornersSB(gray1, pattern_size, c1, 0);
    }
    if (!ok0_out || !ok1_out || c0.size() != c1.size() || c0.empty()) return false;

    cv::TermCriteria subpix_crit(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 20, 1e-3);
    cv::cornerSubPix(gray0, c0, cv::Size(5, 5), cv::Size(-1, -1), subpix_crit);
    cv::cornerSubPix(gray1, c1, cv::Size(5, 5), cv::Size(-1, -1), subpix_crit);

    int cols = pattern_size.width;
    int rows = pattern_size.height;
    cv::Point2f vx0 = c0[cols - 1] - c0[0];
    cv::Point2f vx1 = c1[cols - 1] - c1[0];
    if (vx0.dot(vx1) < 0.0f) {
        std::reverse(c1.begin(), c1.end());
        vx1 = c1[cols - 1] - c1[0];
    }
    if (vx0.x < 0.0f) {
        std::reverse(c0.begin(), c0.end());
        std::reverse(c1.begin(), c1.end());
    }
    cv::Point2f vy0 = c0[(rows - 1) * cols] - c0[0];
    cv::Point2f vy1 = c1[(rows - 1) * cols] - c1[0];
    if (vx0.dot(vx1) <= 0.0f || vy0.dot(vy1) <= 0.0f) return false;
    return true;
}

std::atomic<bool> g_mouse_clicked{false};
void on_mouse(int event, int, int, int, void*) {
    if (event == cv::EVENT_LBUTTONDOWN) {
        g_mouse_clicked.store(true);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string root = resolve_project_root();
    std::string calib_dir = root + "/calib_data";
    ensure_dir(calib_dir);

    int cam_id = 1;
    bool cam_explicit = false;
    int inner_cols = 11;
    int inner_rows = 8;
    bool cols_explicit = false;
    bool rows_explicit = false;
    bool append_mode = false;
    bool auto_capture = false;
    int eye_w = 640;
    int eye_h = 480;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cam" && i + 1 < argc) { cam_id = std::atoi(argv[++i]); cam_explicit = true; }
        else if (a == "--cols" && i + 1 < argc) { inner_cols = std::max(3, std::atoi(argv[++i])); cols_explicit = true; }
        else if (a == "--rows" && i + 1 < argc) { inner_rows = std::max(3, std::atoi(argv[++i])); rows_explicit = true; }
        else if (a == "--append") append_mode = true;
        else if (a == "--auto") auto_capture = true;
    }

    std::vector<cv::Size> cand_patterns;
    if (cols_explicit || rows_explicit) {
        cand_patterns.emplace_back(inner_cols, inner_rows);
        if (inner_cols >= 5 && inner_rows >= 5) {
            cand_patterns.emplace_back(inner_cols - 1, inner_rows - 1);
        }
    } else {
        cand_patterns = {
            cv::Size(12, 9),
            cv::Size(11, 8),
            cv::Size(11, 7),
            cv::Size(10, 7),
            cv::Size(9, 6),
            cv::Size(8, 6)
        };
    }
    bool pattern_locked = false;
    cv::Size pattern_size(inner_cols, inner_rows);

    auto try_open_stereo = [&](int idx, cv::VideoCapture& out_cap) -> bool {
        cv::VideoCapture c;
#ifdef _WIN32
        bool ok = c.open(idx, cv::CAP_DSHOW);
        if (!ok) ok = c.open(idx);
#else
        bool ok = c.open(idx);
#endif
        if (!ok || !c.isOpened()) return false;
        c.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        c.set(cv::CAP_PROP_FRAME_WIDTH, eye_w * 2);
        c.set(cv::CAP_PROP_FRAME_HEIGHT, eye_h);
        c.set(cv::CAP_PROP_FPS, 30);

        cv::Mat f;
        for (int w = 0; w < 5; ++w) c.read(f);
        if (f.empty() || f.cols < 2 * f.rows) return false;
        out_cap = std::move(c);
        return true;
    };

    std::vector<int> cands;
    if (cam_explicit) cands.push_back(cam_id);
    for (int idx : {1, 0, 2, 3}) {
        if (std::find(cands.begin(), cands.end(), idx) == cands.end()) cands.push_back(idx);
    }

    cv::VideoCapture cap;
    int opened_id = -1;
    for (int idx : cands) {
        if (try_open_stereo(idx, cap)) {
            opened_id = idx;
            break;
        }
    }
    if (opened_id < 0 || !cap.isOpened()) {
        std::cerr << "[ERROR] Failed to open side-by-side stereo camera (tried index " << cam_id << " and 0..3).\n";
        return 1;
    }

    int saved_count = 0;
    if (append_mode) {
        for (int idx = 1; idx <= 300; ++idx) {
            char f0[512];
            std::snprintf(f0, sizeof(f0), "%s/left_%02d.png", calib_dir.c_str(), idx);
            FILE* fp = std::fopen(f0, "rb");
            if (fp) { std::fclose(fp); saved_count = idx; }
        }
    }
    bool cleaned_old = append_mode;

    std::printf("======================================================================\n");
    std::printf("[StereoCapture] Opened Stereo Camera #%d (%dx%d per eye)\n", opened_id, eye_w, eye_h);
    std::printf("[StereoCapture] Save directory: %s\n", calib_dir.c_str());
    std::printf("  (Keys work in BOTH camera window AND PowerShell terminal!)\n");
    std::printf("  - [SPACE / S / ENTER / Left-Click] : Take stereo photo\n");
    std::printf("  - [A]                              : Toggle Auto-Capture (currently %s)\n", auto_capture ? "ON" : "OFF");
    std::printf("  - [D / BACKSPACE]                  : Delete last photo\n");
    std::printf("  - [Q / ESC]                        : Finish & Exit (recommend 20~25 pairs)\n");
    std::printf("======================================================================\n");
    std::fflush(stdout);

    const std::string win_name = "Step 1: Stereo Photo Capture [CAM0 Left | CAM1 Right]";
    cv::namedWindow(win_name, cv::WINDOW_AUTOSIZE);
    cv::setMouseCallback(win_name, on_mouse, nullptr);
    bool win_front = false;

    std::vector<std::vector<cv::Point2f>> past_c0, past_c1;
    std::vector<double> past_diag;
    std::vector<cv::Point2f> prev_c0;
    int steady_streak = 0;
    int flash_ok = 0;
    int flash_raw = 0;
    int frame_idx = 0;
    auto last_cap_time = std::chrono::steady_clock::now() - std::chrono::seconds(5);

    while (true) {
        cv::Mat raw;
        if (!cap.read(raw) || raw.empty() || raw.cols < 2 * raw.rows) continue;
        frame_idx++;

        int half_w = raw.cols / 2;
        cv::Mat view0, view1;
        if (half_w != eye_w || raw.rows != eye_h) {
            cv::resize(raw.colRange(0, half_w), view0, cv::Size(eye_w, eye_h));
            cv::resize(raw.colRange(half_w, half_w * 2), view1, cv::Size(eye_w, eye_h));
        } else {
            view0 = raw.colRange(0, half_w).clone();
            view1 = raw.colRange(half_w, half_w * 2).clone();
        }

        cv::Mat gray0, gray1;
        cv::cvtColor(view0, gray0, cv::COLOR_BGR2GRAY);
        cv::cvtColor(view1, gray1, cv::COLOR_BGR2GRAY);

        std::vector<cv::Point2f> c0, c1;
        bool ok0 = false, ok1 = false, detected = false;
        if (pattern_locked) {
            detected = detect_stereo_chessboard(gray0, gray1, pattern_size, true, c0, c1, ok0, ok1);
            if (!detected && (frame_idx % 4 == 0)) {
                detected = detect_stereo_chessboard(gray0, gray1, pattern_size, false, c0, c1, ok0, ok1);
            }
        } else {
            // Probe candidate sizes with fast check; every 6th frame probe primary 11x8 & 12x9 without fast_check
            for (size_t pi = 0; pi < cand_patterns.size(); ++pi) {
                const auto& cp = cand_patterns[pi];
                bool use_fast = !((frame_idx % 6 == 0) && pi < 2);
                bool t0 = false, t1 = false;
                if (detect_stereo_chessboard(gray0, gray1, cp, use_fast, c0, c1, t0, t1)) {
                    pattern_size = cp;
                    inner_cols = cp.width;
                    inner_rows = cp.height;
                    pattern_locked = true;
                    detected = true;
                    ok0 = ok1 = true;
                    std::printf("[StereoCapture] Auto-locked checkerboard: %dx%d inner corners (%dx%d squares)!\n",
                                inner_cols, inner_rows, inner_cols + 1, inner_rows + 1);
                    std::fflush(stdout);
                    break;
                }
                if (pi == 1) { ok0 = t0; ok1 = t1; }
            }
        }

        for (const auto& past : past_c0) {
            for (const auto& pt : past) cv::circle(view0, pt, 2, cv::Scalar(80, 210, 80), cv::FILLED);
        }
        for (const auto& past : past_c1) {
            for (const auto& pt : past) cv::circle(view1, pt, 2, cv::Scalar(80, 210, 80), cv::FILLED);
        }

        if (detected) {
            cv::drawChessboardCorners(view0, pattern_size, c0, true);
            cv::drawChessboardCorners(view1, pattern_size, c1, true);
            if (!prev_c0.empty() && mean_corner_dist(c0, prev_c0) < 2.3) steady_streak++;
            else steady_streak = 1;
            prev_c0 = c0;
        } else {
            if (ok0 && !c0.empty()) cv::drawChessboardCorners(view0, pattern_size, c0, true);
            if (ok1 && !c1.empty()) cv::drawChessboardCorners(view1, pattern_size, c1, true);
            steady_streak = 0;
            prev_c0.clear();
        }

        auto now = std::chrono::steady_clock::now();
        double since_last = std::chrono::duration<double>(now - last_cap_time).count();
        double cur_diag = detected ? board_diag_px(c0) : 0.0;
        bool diverse = true;
        if (detected) {
            for (size_t k = 0; k < past_c0.size(); ++k) {
                double dp = mean_corner_dist(c0, past_c0[k]);
                double ds = std::abs(cur_diag - past_diag[k]) / std::max(1.0, past_diag[k]);
                if (dp < 26.0 && ds < 0.12) { diverse = false; break; }
            }
        }

        int key = cv::waitKey(10);
        int kch = (key >= 0) ? (key & 0xFF) : -1;
#ifdef _WIN32
        while (_kbhit()) {
            int c = _getch();
            if (c == 0 || c == 0xE0) {
                (void)_getch();
            } else {
                kch = c;
            }
        }
#endif
        bool clicked = g_mouse_clicked.exchange(false);

        bool manual_trig = (kch == ' ' || kch == 's' || kch == 'S' || kch == 13 || clicked);
        bool auto_trig = (auto_capture && detected && steady_streak >= 5 && diverse && since_last >= 0.85);

        if (manual_trig || auto_trig) {
            if (!cleaned_old) {
                clear_old_pairs(calib_dir);
                cleaned_old = true;
            }
            saved_count++;
            char f0[512], f1[512];
            std::snprintf(f0, sizeof(f0), "%s/left_%02d.png", calib_dir.c_str(), saved_count);
            std::snprintf(f1, sizeof(f1), "%s/right_%02d.png", calib_dir.c_str(), saved_count);
            cv::imwrite(f0, gray0);
            cv::imwrite(f1, gray1);

            if (detected) {
                past_c0.push_back(c0);
                past_c1.push_back(c1);
                past_diag.push_back(cur_diag);
                flash_ok = 6;
                std::printf("  [Saved #%02d] BOTH cameras verified! (%s & %s)\n", saved_count, f0, f1);
            } else if (ok0 || ok1) {
                if (ok0) past_c0.push_back(c0);
                if (ok1) past_c1.push_back(c1);
                flash_ok = 6;
                std::printf("  [Saved #%02d] Single-eye (%s) edge corners verified! (%s & %s)\n",
                            saved_count, ok0 ? "LEFT" : "RIGHT", f0, f1);
            } else {
                flash_raw = 6;
                std::printf("  [Saved #%02d] Raw stereo pair saved (%s & %s)\n", saved_count, f0, f1);
            }
            last_cap_time = now;
            steady_streak = 0;
            std::fflush(stdout);
        }

        cv::Mat canvas(eye_h + 72, eye_w * 2, CV_8UC3, cv::Scalar(24, 26, 30));
        view0.copyTo(canvas(cv::Rect(0, 72, eye_w, eye_h)));
        view1.copyTo(canvas(cv::Rect(eye_w, 72, eye_w, eye_h)));
        cv::line(canvas, cv::Point(eye_w, 72), cv::Point(eye_w, eye_h + 72), cv::Scalar(90, 90, 90), 2);

        if (flash_ok > 0) {
            cv::rectangle(canvas, cv::Rect(2, 74, eye_w * 2 - 4, eye_h - 4), cv::Scalar(40, 255, 80), 6);
            flash_ok--;
        } else if (flash_raw > 0) {
            cv::rectangle(canvas, cv::Rect(2, 74, eye_w * 2 - 4, eye_h - 4), cv::Scalar(40, 200, 255), 6);
            flash_raw--;
        }

        const char* status_msg = "Show checkerboard to cameras";
        if (detected) status_msg = "BOTH OK (Stereo + Intrinsics) - Shoot!";
        else if (ok0) status_msg = "LEFT-ONLY OK (Left Edge Intrinsics) - Shoot!";
        else if (ok1) status_msg = "RIGHT-ONLY OK (Right Edge Intrinsics) - Shoot!";

        char line1[256], line2[256];
        std::snprintf(line1, sizeof(line1),
                      "Saved: %d  |  Auto [A]: %s  |  %s",
                      saved_count, auto_capture ? "ON" : "OFF", status_msg);
        std::snprintf(line2, sizeof(line2),
                      "[SPACE / Click] Shoot Photo    [A] Auto-Shoot    [D] Delete Last    [Q / ESC] Finish & Quit");

        cv::Scalar col = detected ? cv::Scalar(80, 245, 110)
                                  : ((ok0 || ok1) ? cv::Scalar(255, 220, 70) : cv::Scalar(100, 180, 255));
        cv::putText(canvas, line1, cv::Point(16, 28), cv::FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv::LINE_AA);
        cv::putText(canvas, line2, cv::Point(16, 56), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(210, 215, 220), 1, cv::LINE_AA);

        cv::imshow(win_name, canvas);
        if (!win_front) {
#ifdef _WIN32
            HWND hwnd = FindWindowA(NULL, win_name.c_str());
            if (hwnd) { ShowWindow(hwnd, SW_RESTORE); SetForegroundWindow(hwnd); }
#endif
            win_front = true;
        }

        if (kch == 'q' || kch == 'Q' || kch == 27) break;
        if (kch == 'a' || kch == 'A') {
            auto_capture = !auto_capture;
            std::printf("  [Auto-Capture] %s\n", auto_capture ? "ENABLED" : "DISABLED");
            std::fflush(stdout);
        }
        if ((kch == 'd' || kch == 'D' || kch == 8) && saved_count > 0) {
            char f0[512], f1[512];
            std::snprintf(f0, sizeof(f0), "%s/left_%02d.png", calib_dir.c_str(), saved_count);
            std::snprintf(f1, sizeof(f1), "%s/right_%02d.png", calib_dir.c_str(), saved_count);
            std::remove(f0);
            std::remove(f1);
            saved_count--;
            if (!past_c0.empty()) { past_c0.pop_back(); past_diag.pop_back(); }
            std::printf("  [Deleted] Removed photo #%02d; total saved = %d\n", saved_count + 1, saved_count);
            std::fflush(stdout);
        }
        if (key < 0 && cv::getWindowProperty(win_name, cv::WND_PROP_VISIBLE) < 1.0) break;
    }

    cv::destroyAllWindows();
    std::printf("\n[StereoCapture] Finished! Total stereo pairs saved in %s : %d\n", calib_dir.c_str(), saved_count);
    if (saved_count >= 6) {
        std::printf("[StereoCapture] Now run Step 2 to calibrate:\n");
        std::printf("  .\\OpenVINS-zk-dev\\build_win\\ov_msckf\\calibrate_stereo_win.exe --square_mm 25\n");
    } else {
        std::printf("[StereoCapture] Note: Need at least 6~20 photos before running calibrate_stereo_win.exe!\n");
    }
    return 0;
}
