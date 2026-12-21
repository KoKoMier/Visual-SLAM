/*
 * Interactive Side-by-Side USB Stereo Camera Capture & Intrinsic/Extrinsic Calibrator
 * Saves OpenVINS-ready calibration directly to config/stereo_calib.yaml
 *
 * Usage:
 *   calibrate_stereo_win.exe [--cam 1] [--cols 9] [--rows 6] [--square_mm 20] [--baseline_mm 0] [--target 18] [--calib_only]
 */

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <direct.h>
#else
#include <sys/stat.h>
#endif

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/objdetect.hpp>

#ifndef CV_PI
#define CV_PI 3.1415926535897932384626433832795
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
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

double mean_corner_dist(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += cv::norm(a[i] - b[i]);
    }
    return sum / static_cast<double>(a.size());
}

double board_diag_px(const std::vector<cv::Point2f>& c) {
    if (c.size() < 2) return 0.0;
    float min_x = c[0].x, max_x = c[0].x;
    float min_y = c[0].y, max_y = c[0].y;
    for (const auto& pt : c) {
        min_x = std::min(min_x, pt.x);
        max_x = std::max(max_x, pt.x);
        min_y = std::min(min_y, pt.y);
        max_y = std::max(max_y, pt.y);
    }
    return std::hypot(max_x - min_x, max_y - min_y);
}

bool detect_single_chessboard(const cv::Mat& gray,
                              cv::Size pattern_size,
                              std::vector<cv::Point2f>& c) {
    int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
    bool ok = cv::findChessboardCorners(gray, pattern_size, c, flags);
    bool used_sb = false;
    if (!ok) {
        ok = cv::findChessboardCornersSB(gray, pattern_size, c, 0);
        used_sb = ok;
    }
    if (!ok || c.empty()) return false;
    if (!used_sb) {
        cv::TermCriteria subpix_crit(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 1e-3);
        cv::cornerSubPix(gray, c, cv::Size(7, 7), cv::Size(-1, -1), subpix_crit);
    }
    int cols = pattern_size.width;
    if ((c[cols - 1] - c[0]).x < 0.0f) {
        std::reverse(c.begin(), c.end());
    }
    return true;
}

bool detect_stereo_chessboard(const cv::Mat& gray0, const cv::Mat& gray1,
                              cv::Size pattern_size,
                              std::vector<cv::Point2f>& c0,
                              std::vector<cv::Point2f>& c1,
                              bool thorough = false) {
    int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
    if (!thorough) flags |= cv::CALIB_CB_FAST_CHECK;

    bool ok0 = cv::findChessboardCorners(gray0, pattern_size, c0, flags);
    bool used_sb0 = false;
    if (!ok0 && thorough) {
        ok0 = cv::findChessboardCornersSB(gray0, pattern_size, c0, 0);
        used_sb0 = ok0;
    }
    if (!ok0) return false;

    bool ok1 = cv::findChessboardCorners(gray1, pattern_size, c1, flags);
    bool used_sb1 = false;
    if (!ok1 && thorough) {
        ok1 = cv::findChessboardCornersSB(gray1, pattern_size, c1, 0);
        used_sb1 = ok1;
    }
    if (!ok1 || c0.size() != c1.size() || c0.empty()) return false;

    cv::TermCriteria subpix_crit(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 1e-3);
    if (!used_sb0) cv::cornerSubPix(gray0, c0, cv::Size(7, 7), cv::Size(-1, -1), subpix_crit);
    if (!used_sb1) cv::cornerSubPix(gray1, c1, cv::Size(7, 7), cv::Size(-1, -1), subpix_crit);

    int cols = pattern_size.width;
    int rows = pattern_size.height;

    // Canonicalize orientation so left & right never disagree by 180 deg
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

    // Verify stereo disparity is positive (u_left > u_right) and vertical shift is reasonable
    double sum_disp = 0.0;
    double sum_dv = 0.0;
    for (size_t i = 0; i < c0.size(); ++i) {
        sum_disp += (c0[i].x - c1[i].x);
        sum_dv += std::abs(c0[i].y - c1[i].y);
    }
    double mean_disp = sum_disp / c0.size();
    double mean_dv = sum_dv / c0.size();
    if (mean_disp < 2.0 || mean_dv > 60.0) return false;

    return true;
}

double compute_view_reproj_err(const std::vector<cv::Point3f>& obj,
                               const std::vector<cv::Point2f>& img_pts,
                               const cv::Mat& rvec, const cv::Mat& tvec,
                               const cv::Mat& K, const cv::Mat& D) {
    std::vector<cv::Point2f> proj;
    cv::projectPoints(obj, rvec, tvec, K, D, proj);
    double sq = 0.0;
    for (size_t i = 0; i < obj.size(); ++i) {
        double dx = img_pts[i].x - proj[i].x;
        double dy = img_pts[i].y - proj[i].y;
        sq += dx * dx + dy * dy;
    }
    return std::sqrt(sq / static_cast<double>(obj.size()));
}

} // namespace

int main(int argc, char** argv) {
    std::string root = resolve_project_root();
    std::string calib_dir = root + "/calib_data";
    std::string config_dir = root + "/config";
    ensure_dir(calib_dir);
    ensure_dir(config_dir);

    // Default for "12x9" board: auto-supports both 12x9 inner corners AND 12x9 squares (= 11x8 inner corners)
    int inner_cols = 11;
    int inner_rows = 8;
    double square_mm = 20.0;
    bool cols_explicit = false;
    bool rows_explicit = false;

    // Load exact square_mm generated by gen_chessboard.exe if available
    {
        std::ifstream mfs(calib_dir + "/board_meta.txt");
        if (mfs.is_open()) {
            int mc = 0, mr = 0;
            double msq = 0.0;
            if (mfs >> mc >> mr >> msq) {
                if (mc >= 3 && mr >= 3 && msq >= 3.0) {
                    inner_cols = mc;
                    inner_rows = mr;
                    square_mm = msq;
                }
            }
        }
    }

    int cam_id = 1;
    bool cam_explicit = false;
    int eye_w = 640;
    int eye_h = 480;
    int target_pairs = 18;
    double baseline_override_mm = 0.0;
    bool calib_only = true;
    bool no_gui = false;
    std::string out_yaml = config_dir + "/stereo_calib.yaml";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cam" && i + 1 < argc) { cam_id = std::atoi(argv[++i]); cam_explicit = true; }
        else if (a == "--cols" && i + 1 < argc) { inner_cols = std::max(3, std::atoi(argv[++i])); cols_explicit = true; }
        else if (a == "--rows" && i + 1 < argc) { inner_rows = std::max(3, std::atoi(argv[++i])); rows_explicit = true; }
        else if (a == "--square_mm" && i + 1 < argc) square_mm = std::max(2.0, std::atof(argv[++i]));
        else if (a == "--baseline_mm" && i + 1 < argc) baseline_override_mm = std::atof(argv[++i]);
        else if (a == "--target" && i + 1 < argc) target_pairs = std::max(6, std::atoi(argv[++i]));
        else if (a == "--out" && i + 1 < argc) out_yaml = argv[++i];
        else if (a == "--calib_only") calib_only = true;
        else if (a == "--live") calib_only = false;
        else if (a == "--no_gui") no_gui = true;
    }

    // Candidate patterns before first lock:
    // Checks larger inner-corner interpretation (e.g. 12x9 inner) FIRST, then squares-1 interpretation (11x8 inner = 12x9 squares)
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
    double square_m = square_mm * 1e-3;

    std::vector<std::vector<cv::Point2f>> pts0_all, pts1_all;
    std::vector<std::vector<cv::Point2f>> pts0_mono, pts1_mono;
    std::vector<double> diag_all;
    cv::Mat sample_left, sample_right;

    if (calib_only) {
        std::vector<std::pair<int, std::pair<cv::Mat, cv::Mat>>> raw_pairs;
        for (int idx = 1; idx <= 300; ++idx) {
            char f0[512], f1[512];
            std::snprintf(f0, sizeof(f0), "%s/left_%02d.png", calib_dir.c_str(), idx);
            std::snprintf(f1, sizeof(f1), "%s/right_%02d.png", calib_dir.c_str(), idx);
            cv::Mat g0 = cv::imread(f0, cv::IMREAD_GRAYSCALE);
            cv::Mat g1 = cv::imread(f1, cv::IMREAD_GRAYSCALE);
            if (g0.empty() || g1.empty()) continue;
            eye_w = g0.cols;
            eye_h = g0.rows;
            raw_pairs.push_back({idx, {g0, g1}});
        }
        int found_files = static_cast<int>(raw_pairs.size());
        if (found_files == 0) {
            std::cerr << "\n[ERROR] No captured stereo photos (left_01.png / right_01.png) found in " << calib_dir << "!\n"
                      << "        Please run Step 1 first to take 15~25 stereo photos:\n"
                      << "        .\\OpenVINS-zk-dev\\build_win\\ov_msckf\\capture_stereo_win.exe --cam 1\n";
            return 1;
        }

        // Lock checkerboard grid size from the first stereo-overlap (or single-eye) frame
        for (const auto& item : raw_pairs) {
            std::vector<cv::Point2f> c0, c1;
            for (const auto& cp : cand_patterns) {
                if (detect_stereo_chessboard(item.second.first, item.second.second, cp, c0, c1, true)) {
                    pattern_size = cp;
                    inner_cols = cp.width;
                    inner_rows = cp.height;
                    pattern_locked = true;
                    break;
                }
            }
            if (pattern_locked) break;
        }
        if (!pattern_locked) {
            for (const auto& item : raw_pairs) {
                std::vector<cv::Point2f> c;
                for (const auto& cp : cand_patterns) {
                    if (detect_single_chessboard(item.second.first, cp, c) ||
                        detect_single_chessboard(item.second.second, cp, c)) {
                        pattern_size = cp;
                        inner_cols = cp.width;
                        inner_rows = cp.height;
                        pattern_locked = true;
                        break;
                    }
                }
                if (pattern_locked) break;
            }
        }
        if (pattern_locked) {
            std::printf("[StereoCalib] Auto-detected board grid: %dx%d inner corners (%dx%d squares)\n",
                        inner_cols, inner_rows, inner_cols + 1, inner_rows + 1);
        }

        for (const auto& item : raw_pairs) {
            int idx = item.first;
            const cv::Mat& g0 = item.second.first;
            const cv::Mat& g1 = item.second.second;
            std::vector<cv::Point2f> c0, c1;
            if (detect_stereo_chessboard(g0, g1, pattern_size, c0, c1, true)) {
                pts0_all.push_back(c0);
                pts1_all.push_back(c1);
                pts0_mono.push_back(c0);
                pts1_mono.push_back(c1);
                sample_left = g0;
                sample_right = g1;
                std::printf("  [Pair #%02d] Stereo BOTH valid (intrinsics + baseline)\n", idx);
            } else {
                bool ok0 = detect_single_chessboard(g0, pattern_size, c0);
                bool ok1 = detect_single_chessboard(g1, pattern_size, c1);
                if (ok0) pts0_mono.push_back(c0);
                if (ok1) pts1_mono.push_back(c1);
                if (ok0 || ok1) {
                    std::printf("  [Pair #%02d] %s-only valid (used for %s edge intrinsics!)\n",
                                idx, ok0 ? "Left" : "Right", ok0 ? "CAM0" : "CAM1");
                } else {
                    std::printf("  [Pair #%02d] Skipped (board incomplete/blurry)\n", idx);
                }
            }
        }
        std::printf("[StereoCalib] Summary: CAM0 mono=%zu, CAM1 mono=%zu, Stereo overlap=%zu (total files=%d)\n",
                    pts0_mono.size(), pts1_mono.size(), pts0_all.size(), found_files);
    } else {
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

        std::printf("======================================================================\n");
        std::printf("[StereoCalib] Opened Stereo Camera #%d (%dx%d per eye)\n", opened_id, eye_w, eye_h);
        std::printf("[StereoCalib] Board: %dx%d inner corners, square = %.2f mm\n", inner_cols, inner_rows, square_mm);
        std::printf("[StereoCalib] Controls:\n");
        std::printf("  - Auto-captures when board is steady at a new position/angle (%d pairs)\n", target_pairs);
        std::printf("  - [SPACE / S] : Manual capture current pair\n");
        std::printf("  - [C / ENTER] : Run calibration immediately (need >= 8 pairs)\n");
        std::printf("  - [A]         : Toggle Auto-Capture ON/OFF\n");
        std::printf("  - [D]         : Delete last captured pair\n");
        std::printf("  - [Q / ESC]   : Quit\n");
        std::printf("======================================================================\n");
        std::fflush(stdout);

        const std::string win_name = "OpenVINS Stereo Calibrator [CAM0 Left | CAM1 Right]";
        cv::namedWindow(win_name, cv::WINDOW_AUTOSIZE);
        bool win_brought_front = false;

        bool auto_capture = true;
        int steady_streak = 0;
        std::vector<cv::Point2f> prev_c0;
        auto last_cap_time = std::chrono::steady_clock::now() - std::chrono::seconds(5);
        int flash_frames = 0;

        while (true) {
            cv::Mat raw;
            if (!cap.read(raw) || raw.empty()) continue;
            if (raw.cols < 2 * raw.rows) continue;

            int half_w = raw.cols / 2;
            cv::Mat bgr0 = raw.colRange(0, half_w);
            cv::Mat bgr1 = raw.colRange(half_w, half_w * 2);
            cv::Mat view0, view1;
            if (bgr0.cols != eye_w || bgr0.rows != eye_h) {
                cv::resize(bgr0, view0, cv::Size(eye_w, eye_h));
                cv::resize(bgr1, view1, cv::Size(eye_w, eye_h));
            } else {
                view0 = bgr0.clone();
                view1 = bgr1.clone();
            }

            cv::Mat gray0, gray1;
            cv::cvtColor(view0, gray0, cv::COLOR_BGR2GRAY);
            cv::cvtColor(view1, gray1, cv::COLOR_BGR2GRAY);

            std::vector<cv::Point2f> c0, c1;
            bool detected = false;
            if (pattern_locked) {
                detected = detect_stereo_chessboard(gray0, gray1, pattern_size, c0, c1);
            } else {
                for (const auto& cp : cand_patterns) {
                    if (detect_stereo_chessboard(gray0, gray1, cp, c0, c1)) {
                        pattern_size = cp;
                        inner_cols = cp.width;
                        inner_rows = cp.height;
                        pattern_locked = true;
                        detected = true;
                        std::printf("[StereoCalib] Auto-locked checkerboard: %dx%d inner corners (%dx%d squares)!\n",
                                    inner_cols, inner_rows, inner_cols + 1, inner_rows + 1);
                        std::fflush(stdout);
                        break;
                    }
                }
            }

            // Draw previously sampled corner coverage dots in Left view
            for (const auto& past : pts0_all) {
                for (const auto& pt : past) {
                    cv::circle(view0, pt, 2, cv::Scalar(80, 210, 80), cv::FILLED);
                }
            }

            if (detected) {
                cv::drawChessboardCorners(view0, pattern_size, c0, true);
                cv::drawChessboardCorners(view1, pattern_size, c1, true);

                if (!prev_c0.empty() && mean_corner_dist(c0, prev_c0) < 2.3) {
                    steady_streak++;
                } else {
                    steady_streak = 1;
                }
                prev_c0 = c0;
            } else {
                steady_streak = 0;
                prev_c0.clear();
            }

            auto now = std::chrono::steady_clock::now();
            double since_last = std::chrono::duration<double>(now - last_cap_time).count();

            bool diverse_enough = true;
            double cur_diag = detected ? board_diag_px(c0) : 0.0;
            if (detected) {
                for (size_t k = 0; k < pts0_all.size(); ++k) {
                    double d_pos = mean_corner_dist(c0, pts0_all[k]);
                    double d_scale = std::abs(cur_diag - diag_all[k]) / std::max(1.0, diag_all[k]);
                    if (d_pos < 26.0 && d_scale < 0.12) {
                        diverse_enough = false;
                        break;
                    }
                }
            }

            int key = cv::waitKey(15);
            int kch = (key >= 0) ? (key & 0xFF) : -1;

            bool want_save = false;
            if (detected && (kch == ' ' || kch == 's' || kch == 'S')) {
                want_save = true;
            } else if (detected && auto_capture && steady_streak >= 5 && diverse_enough && since_last >= 0.85) {
                want_save = true;
            }

            if (want_save) {
                pts0_all.push_back(c0);
                pts1_all.push_back(c1);
                diag_all.push_back(cur_diag);
                sample_left = gray0.clone();
                sample_right = gray1.clone();

                int idx = static_cast<int>(pts0_all.size());
                char f0[512], f1[512];
                std::snprintf(f0, sizeof(f0), "%s/left_%02d.png", calib_dir.c_str(), idx);
                std::snprintf(f1, sizeof(f1), "%s/right_%02d.png", calib_dir.c_str(), idx);
                cv::imwrite(f0, gray0);
                cv::imwrite(f1, gray1);

                last_cap_time = now;
                steady_streak = 0;
                flash_frames = 5;
                std::printf("  [Captured %2d / %2d] Saved left_%02d.png & right_%02d.png (diag=%.0f px)\n",
                            idx, target_pairs, idx, idx, cur_diag);
                std::fflush(stdout);
            }

            // Build side-by-side HUD canvas
            cv::Mat canvas(eye_h + 72, eye_w * 2, CV_8UC3, cv::Scalar(24, 26, 30));
            view0.copyTo(canvas(cv::Rect(0, 72, eye_w, eye_h)));
            view1.copyTo(canvas(cv::Rect(eye_w, 72, eye_w, eye_h)));
            cv::line(canvas, cv::Point(eye_w, 72), cv::Point(eye_w, eye_h + 72), cv::Scalar(90, 90, 90), 2);

            if (flash_frames > 0) {
                cv::rectangle(canvas, cv::Rect(2, 74, eye_w * 2 - 4, eye_h - 4), cv::Scalar(40, 255, 80), 6);
                flash_frames--;
            }

            char line1[256], line2[256];
            std::snprintf(line1, sizeof(line1),
                          "Captured: %zu / %d  |  Board: %dx%d (%.1f mm)  |  Auto-Cap [A]: %s  |  Status: %s",
                          pts0_all.size(), target_pairs, inner_cols, inner_rows, square_mm,
                          auto_capture ? "ON" : "OFF",
                          detected ? (diverse_enough ? "LOCKED - Hold steady!" : "Move/tilt board to new area")
                                   : "Show full 12x9 checkerboard to BOTH lenses");
            std::snprintf(line2, sizeof(line2),
                          "[SPACE] Manual Shot   [C / ENTER] Calibrate Now (%s)   [D] Undo Last   [Q / ESC] Quit",
                          pts0_all.size() >= 8 ? "READY" : "need >=8");

            cv::Scalar st_col = detected ? (diverse_enough ? cv::Scalar(80, 245, 110) : cv::Scalar(80, 210, 255))
                                         : cv::Scalar(110, 140, 255);
            cv::putText(canvas, line1, cv::Point(16, 28), cv::FONT_HERSHEY_SIMPLEX, 0.58, st_col, 2, cv::LINE_AA);
            cv::putText(canvas, line2, cv::Point(16, 56), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(210, 215, 220), 1, cv::LINE_AA);

            // Progress bar
            int bar_w = static_cast<int>(std::min(1.0, static_cast<double>(pts0_all.size()) / target_pairs) * (eye_w * 2));
            cv::rectangle(canvas, cv::Rect(0, 68, bar_w, 4), cv::Scalar(60, 230, 100), cv::FILLED);

            cv::imshow(win_name, canvas);
            if (!win_brought_front) {
#ifdef _WIN32
                HWND hwnd = FindWindowA(NULL, win_name.c_str());
                if (hwnd) {
                    ShowWindow(hwnd, SW_RESTORE);
                    SetForegroundWindow(hwnd);
                }
#endif
                win_brought_front = true;
            }

            if (kch == 'q' || kch == 'Q' || kch == 27) {
                cv::destroyWindow(win_name);
                std::printf("[StereoCalib] Aborted by user.\n");
                return 0;
            }
            if (kch == 'a' || kch == 'A') {
                auto_capture = !auto_capture;
            }
            if ((kch == 'd' || kch == 'D' || kch == 8) && !pts0_all.empty()) {
                pts0_all.pop_back();
                pts1_all.pop_back();
                diag_all.pop_back();
                std::printf("  [Undo] Removed last pair; remaining = %zu\n", pts0_all.size());
            }
            if ((kch == 'c' || kch == 'C' || kch == 13) && pts0_all.size() >= 6) {
                break;
            }
            if (static_cast<int>(pts0_all.size()) >= target_pairs) {
                cv::waitKey(250);
                break;
            }
            if (key < 0 && cv::getWindowProperty(win_name, cv::WND_PROP_VISIBLE) < 1.0) {
                return 0;
            }
        }
        cv::destroyWindow(win_name);
    }

    if (pts0_all.size() < 6) {
        std::cerr << "[ERROR] Need at least 6 valid stereo checkerboard pairs to calibrate (got "
                  << pts0_all.size() << ").\n";
        return 1;
    }

    std::printf("\n[StereoCalib] Computing intrinsic & stereo calibration on %zu pairs...\n", pts0_all.size());
    std::fflush(stdout);

    std::vector<cv::Point3f> obj_template;
    for (int r = 0; r < inner_rows; ++r) {
        for (int c = 0; c < inner_cols; ++c) {
            obj_template.emplace_back(static_cast<float>(c * square_m),
                                      static_cast<float>(r * square_m),
                                      0.0f);
        }
    }

    if (pts0_mono.empty()) pts0_mono = pts0_all;
    if (pts1_mono.empty()) pts1_mono = pts1_all;

    std::vector<std::vector<cv::Point3f>> obj_pts0(pts0_mono.size(), obj_template);
    std::vector<std::vector<cv::Point3f>> obj_pts1(pts1_mono.size(), obj_template);
    cv::Size img_size(eye_w, eye_h);

    // Stage 1: Calibrate each camera's intrinsics across its FULL FOV (including single-eye edge views!)
    int mono_flags = cv::CALIB_FIX_K3;
    cv::Mat K0, D0, K1, D1;
    std::vector<cv::Mat> rvecs0, tvecs0, rvecs1, tvecs1;
    double rms0 = cv::calibrateCamera(obj_pts0, pts0_mono, img_size, K0, D0, rvecs0, tvecs0, mono_flags);
    double rms1 = cv::calibrateCamera(obj_pts1, pts1_mono, img_size, K1, D1, rvecs1, tvecs1, mono_flags);

    auto filter_mono_outliers = [&](std::vector<std::vector<cv::Point2f>>& pts,
                                    const std::vector<cv::Mat>& rvs,
                                    const std::vector<cv::Mat>& tvs,
                                    cv::Mat& K, cv::Mat& D, double& rms) {
        if (pts.size() < 10) return;
        std::vector<double> errs(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) {
            errs[i] = compute_view_reproj_err(obj_template, pts[i], rvs[i], tvs[i], K, D);
        }
        std::vector<double> sorted_e = errs;
        std::sort(sorted_e.begin(), sorted_e.end());
        double thresh = std::max(1.5, 2.2 * sorted_e[sorted_e.size() / 2]);
        std::vector<std::vector<cv::Point2f>> clean;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (errs[i] <= thresh) clean.push_back(pts[i]);
        }
        if (clean.size() >= 8 && clean.size() < pts.size()) {
            pts.swap(clean);
            std::vector<std::vector<cv::Point3f>> op(pts.size(), obj_template);
            std::vector<cv::Mat> nr, nt;
            rms = cv::calibrateCamera(op, pts, img_size, K, D, nr, nt, mono_flags);
        }
    };
    filter_mono_outliers(pts0_mono, rvecs0, tvecs0, K0, D0, rms0);
    filter_mono_outliers(pts1_mono, rvecs1, tvecs1, K1, D1, rms1);

    // Filter stereo-overlap outliers using the calibrated intrinsics
    if (pts0_all.size() >= 8) {
        std::vector<double> pair_errs(pts0_all.size());
        for (size_t i = 0; i < pts0_all.size(); ++i) {
            cv::Mat rv0, tv0, rv1, tv1;
            cv::solvePnP(obj_template, pts0_all[i], K0, D0, rv0, tv0);
            cv::solvePnP(obj_template, pts1_all[i], K1, D1, rv1, tv1);
            double e0 = compute_view_reproj_err(obj_template, pts0_all[i], rv0, tv0, K0, D0);
            double e1 = compute_view_reproj_err(obj_template, pts1_all[i], rv1, tv1, K1, D1);
            pair_errs[i] = std::max(e0, e1);
        }
        std::vector<double> sorted_e = pair_errs;
        std::sort(sorted_e.begin(), sorted_e.end());
        double thresh = std::max(1.6, 2.2 * sorted_e[sorted_e.size() / 2]);
        std::vector<std::vector<cv::Point2f>> clean0, clean1;
        for (size_t i = 0; i < pts0_all.size(); ++i) {
            if (pair_errs[i] <= thresh) {
                clean0.push_back(pts0_all[i]);
                clean1.push_back(pts1_all[i]);
            }
        }
        if (clean0.size() >= 6 && clean0.size() < pts0_all.size()) {
            std::printf("[StereoCalib] Filtered %zu stereo outlier pair(s), keeping %zu clean overlap pairs.\n",
                        pts0_all.size() - clean0.size(), clean0.size());
            pts0_all.swap(clean0);
            pts1_all.swap(clean1);
        }
    }

    // Stage 2: Lock full-FOV intrinsics (CALIB_FIX_INTRINSIC) and solve exact R_1to0, T_1to0 on overlap pairs!
    std::vector<std::vector<cv::Point3f>> obj_pts(pts0_all.size(), obj_template);
    cv::Mat R_1to0, T_1to0, E, F;
    int stereo_flags = cv::CALIB_FIX_INTRINSIC;
    cv::TermCriteria stereo_crit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 120, 1e-6);
    double rms_stereo = cv::stereoCalibrate(
        obj_pts, pts0_all, pts1_all,
        K0, D0, K1, D1, img_size,
        R_1to0, T_1to0, E, F,
        stereo_flags, stereo_crit);

    double baseline_m = cv::norm(T_1to0);
    if (baseline_override_mm > 5.0 && baseline_m > 1e-6) {
        double target_m = baseline_override_mm * 1e-3;
        T_1to0 *= (target_m / baseline_m);
        baseline_m = target_m;
    }

    cv::Mat rvec_rel;
    cv::Rodrigues(R_1to0, rvec_rel);
    const double rad2deg = 180.0 / CV_PI;

    auto d_at = [](const cv::Mat& D, int idx) -> double {
        if (idx >= static_cast<int>(D.total())) return 0.0;
        return D.reshape(1, 1).at<double>(0, idx);
    };

    cv::Mat intr0(1, 8, CV_64F);
    intr0.at<double>(0, 0) = K0.at<double>(0, 0);
    intr0.at<double>(0, 1) = K0.at<double>(1, 1);
    intr0.at<double>(0, 2) = K0.at<double>(0, 2);
    intr0.at<double>(0, 3) = K0.at<double>(1, 2);
    intr0.at<double>(0, 4) = d_at(D0, 0);
    intr0.at<double>(0, 5) = d_at(D0, 1);
    intr0.at<double>(0, 6) = d_at(D0, 2);
    intr0.at<double>(0, 7) = d_at(D0, 3);

    cv::Mat intr1(1, 8, CV_64F);
    intr1.at<double>(0, 0) = K1.at<double>(0, 0);
    intr1.at<double>(0, 1) = K1.at<double>(1, 1);
    intr1.at<double>(0, 2) = K1.at<double>(0, 2);
    intr1.at<double>(0, 3) = K1.at<double>(1, 2);
    intr1.at<double>(0, 4) = d_at(D1, 0);
    intr1.at<double>(0, 5) = d_at(D1, 1);
    intr1.at<double>(0, 6) = d_at(D1, 2);
    intr1.at<double>(0, 7) = d_at(D1, 3);

    {
        cv::FileStorage fs(out_yaml, cv::FileStorage::WRITE);
        fs << "image_width" << eye_w;
        fs << "image_height" << eye_h;
        fs << "num_pairs" << static_cast<int>(pts0_all.size());
        fs << "square_mm" << square_mm;
        fs << "rms_cam0_px" << rms0;
        fs << "rms_cam1_px" << rms1;
        fs << "rms_stereo_px" << rms_stereo;
        fs << "baseline_m" << baseline_m;
        fs << "cam0_intrinsics" << intr0;
        fs << "cam1_intrinsics" << intr1;
        fs << "K0" << K0;
        fs << "D0" << D0;
        fs << "K1" << K1;
        fs << "D1" << D1;
        fs << "R_1to0" << R_1to0;
        fs << "T_1to0" << T_1to0;
    }

    std::printf("\n======================================================================\n");
    std::printf("  STEREO CALIBRATION COMPLETE!  Saved -> %s\n", out_yaml.c_str());
    std::printf("----------------------------------------------------------------------\n");
    std::printf("  Resolution     : %d x %d (per eye), %zu valid stereo pairs\n", eye_w, eye_h, pts0_all.size());
    std::printf("  Reproj RMS     : cam0 = %.3f px | cam1 = %.3f px | stereo = %.3f px\n", rms0, rms1, rms_stereo);
    std::printf("  CAM0 [fx,fy,cx,cy] : [%.3f, %.3f, %.3f, %.3f]\n",
                K0.at<double>(0, 0), K0.at<double>(1, 1), K0.at<double>(0, 2), K0.at<double>(1, 2));
    std::printf("  CAM0 [k1,k2,p1,p2] : [%.6f, %.6f, %.6f, %.6f]\n",
                d_at(D0, 0), d_at(D0, 1), d_at(D0, 2), d_at(D0, 3));
    std::printf("  CAM1 [fx,fy,cx,cy] : [%.3f, %.3f, %.3f, %.3f]\n",
                K1.at<double>(0, 0), K1.at<double>(1, 1), K1.at<double>(0, 2), K1.at<double>(1, 2));
    std::printf("  CAM1 [k1,k2,p1,p2] : [%.6f, %.6f, %.6f, %.6f]\n",
                d_at(D1, 0), d_at(D1, 1), d_at(D1, 2), d_at(D1, 3));
    std::printf("  Stereo Baseline    : %.2f mm  (T_1to0 = [%.4f, %.4f, %.4f] m)\n",
                baseline_m * 1000.0, T_1to0.at<double>(0), T_1to0.at<double>(1), T_1to0.at<double>(2));
    std::printf("  Relative Rot (deg) : [%.3f, %.3f, %.3f]\n",
                rvec_rel.at<double>(0) * rad2deg, rvec_rel.at<double>(1) * rad2deg, rvec_rel.at<double>(2) * rad2deg);
    std::printf("----------------------------------------------------------------------\n");
    std::printf("  run_openvins_win.exe will now AUTOMATICALLY load %s!\n", out_yaml.c_str());
    std::printf("======================================================================\n");
    std::fflush(stdout);

    if (!no_gui && !sample_left.empty() && !sample_right.empty()) {
        cv::Mat R1, R2, P1, P2, Q, map0x, map0y, map1x, map1y;
        cv::stereoRectify(K0, D0, K1, D1, img_size, R_1to0, T_1to0, R1, R2, P1, P2, Q);
        cv::initUndistortRectifyMap(K0, D0, R1, P1, img_size, CV_32FC1, map0x, map0y);
        cv::initUndistortRectifyMap(K1, D1, R2, P2, img_size, CV_32FC1, map1x, map1y);

        cv::Mat rect0, rect1, c_rect0, c_rect1;
        cv::remap(sample_left, rect0, map0x, map0y, cv::INTER_LINEAR);
        cv::remap(sample_right, rect1, map1x, map1y, cv::INTER_LINEAR);
        cv::cvtColor(rect0, c_rect0, cv::COLOR_GRAY2BGR);
        cv::cvtColor(rect1, c_rect1, cv::COLOR_GRAY2BGR);

        cv::Mat epipolar(eye_h + 44, eye_w * 2, CV_8UC3, cv::Scalar(24, 26, 30));
        c_rect0.copyTo(epipolar(cv::Rect(0, 44, eye_w, eye_h)));
        c_rect1.copyTo(epipolar(cv::Rect(eye_w, 44, eye_w, eye_h)));
        for (int y = 44 + 24; y < eye_h + 44; y += 32) {
            cv::line(epipolar, cv::Point(0, y), cv::Point(eye_w * 2, y), cv::Scalar(0, 220, 90), 1);
        }
        char hdr[256];
        std::snprintf(hdr, sizeof(hdr),
                      "Calibration Saved! Stereo RMS = %.3f px | Baseline = %.1f mm | Green lines = Epipolar check (Press Q/SPACE to close)",
                      rms_stereo, baseline_m * 1000.0);
        cv::putText(epipolar, hdr, cv::Point(14, 28), cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(90, 245, 130), 2, cv::LINE_AA);

        const std::string rwin = "Stereo Rectification Epipolar Check";
        cv::namedWindow(rwin, cv::WINDOW_AUTOSIZE);
        cv::imshow(rwin, epipolar);
        while (true) {
            int k = cv::waitKey(30);
            if (k >= 0) {
                int ch = k & 0xFF;
                if (ch == 'q' || ch == 'Q' || ch == 27 || ch == ' ' || ch == 13) break;
            } else if (cv::getWindowProperty(rwin, cv::WND_PROP_VISIBLE) < 1.0) {
                break;
            }
        }
        cv::destroyAllWindows();
    }

    return 0;
}
