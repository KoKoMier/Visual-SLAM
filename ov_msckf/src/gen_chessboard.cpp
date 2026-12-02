/*
 * Checkerboard Pattern Generator & On-Screen Display for Stereo Camera Calibration
 * Usage:
 *   gen_chessboard.exe [--cols 9] [--rows 6] [--square_mm 20] [--out <png_path>] [--no_gui]
 */

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#ifndef DESKTOPHORZRES
#define DESKTOPHORZRES 118
#endif
#ifndef DESKTOPVERTRES
#define DESKTOPVERTRES 117
#endif
#else
#include <sys/stat.h>
#endif

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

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

void save_board_meta(const std::string& meta_path, int cols, int rows, double square_mm) {
    std::ofstream ofs(meta_path, std::ios::out | std::ios::trunc);
    if (ofs.is_open()) {
        ofs << cols << " " << rows << " " << square_mm << "\n";
    }
}

cv::Mat build_checkerboard_image(int inner_cols, int inner_rows, int sq_px, double square_mm, double px_per_mm, bool with_footer) {
    const int num_sq_x = inner_cols + 1;
    const int num_sq_y = inner_rows + 1;
    const int margin_px = std::max(sq_px, 48);
    const int footer_px = with_footer ? 64 : 0;

    const int img_w = num_sq_x * sq_px + 2 * margin_px;
    const int img_h = num_sq_y * sq_px + 2 * margin_px + footer_px;

    cv::Mat canvas(img_h, img_w, CV_8UC3, cv::Scalar(255, 255, 255));

    for (int r = 0; r < num_sq_y; ++r) {
        for (int c = 0; c < num_sq_x; ++c) {
            if ((r + c) % 2 == 0) {
                cv::Rect rect(margin_px + c * sq_px, margin_px + r * sq_px, sq_px, sq_px);
                cv::rectangle(canvas, rect, cv::Scalar(0, 0, 0), cv::FILLED);
            }
        }
    }

    if (with_footer) {
        int y_base = num_sq_y * sq_px + 2 * margin_px + 18;
        char info[256];
        std::snprintf(info, sizeof(info),
                      "Inner Corners: %dx%d | Square: %.1f mm | [+/-] Resize  [F] Fullscreen  [Q/ESC] Quit",
                      inner_cols, inner_rows, square_mm);
        cv::putText(canvas, info, cv::Point(margin_px, y_base),
                    cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(90, 90, 90), 1, cv::LINE_AA);

        // Draw a 100 mm physical reference ruler bar in the bottom quiet zone
        int bar_px = std::max(20, static_cast<int>(std::llround(100.0 * px_per_mm)));
        if (margin_px + bar_px + 140 < img_w) {
            int y_bar = y_base + 24;
            cv::line(canvas, cv::Point(margin_px, y_bar), cv::Point(margin_px + bar_px, y_bar), cv::Scalar(60, 60, 60), 2);
            cv::line(canvas, cv::Point(margin_px, y_bar - 5), cv::Point(margin_px, y_bar + 5), cv::Scalar(60, 60, 60), 2);
            cv::line(canvas, cv::Point(margin_px + bar_px, y_bar - 5), cv::Point(margin_px + bar_px, y_bar + 5), cv::Scalar(60, 60, 60), 2);
            cv::putText(canvas, "100 mm (10 cm) scale check", cv::Point(margin_px + bar_px + 12, y_bar + 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(100, 100, 100), 1, cv::LINE_AA);
        }
    }
    return canvas;
}

} // namespace

int main(int argc, char** argv) {
    // 12x9 squares = 11x8 inner corners
    int inner_cols = 11;
    int inner_rows = 8;
    double square_mm = 20.0;
    bool no_gui = false;
    std::string out_png;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cols" && i + 1 < argc) inner_cols = std::max(3, std::atoi(argv[++i]));
        else if (a == "--rows" && i + 1 < argc) inner_rows = std::max(3, std::atoi(argv[++i]));
        else if (a == "--square_mm" && i + 1 < argc) square_mm = std::max(5.0, std::atof(argv[++i]));
        else if (a == "--out" && i + 1 < argc) out_png = argv[++i];
        else if (a == "--no_gui") no_gui = true;
    }

    double px_per_mm = 96.0 / 25.4;
    int screen_w = 1920;
    int screen_h = 1080;

#ifdef _WIN32
    if (HMODULE hUser32 = GetModuleHandleA("user32.dll")) {
        using SetDpiFn = BOOL(WINAPI*)();
        if (auto fn = reinterpret_cast<SetDpiFn>(GetProcAddress(hUser32, "SetProcessDPIAware"))) {
            fn();
        }
    }
    HDC hdc = GetDC(NULL);
    if (hdc) {
        int horz_mm = GetDeviceCaps(hdc, HORZSIZE);
        int vert_mm = GetDeviceCaps(hdc, VERTSIZE);
        int desk_w = GetDeviceCaps(hdc, DESKTOPHORZRES);
        int desk_h = GetDeviceCaps(hdc, DESKTOPVERTRES);
        int log_w = GetDeviceCaps(hdc, HORZRES);
        int log_h = GetDeviceCaps(hdc, VERTRES);
        ReleaseDC(NULL, hdc);

        if (desk_w >= 640 && desk_h >= 480) {
            screen_w = desk_w;
            screen_h = desk_h;
        } else if (log_w >= 640 && log_h >= 480) {
            screen_w = log_w;
            screen_h = log_h;
        }
        if (horz_mm >= 120 && vert_mm >= 80) {
            px_per_mm = 0.5 * (static_cast<double>(screen_w) / horz_mm + static_cast<double>(screen_h) / vert_mm);
        }
    }
#endif

    // Ensure board fits comfortably within 82% of screen dimensions
    double max_sq_w = (0.82 * screen_w) / (inner_cols + 3.0);
    double max_sq_h = (0.80 * screen_h - 64.0) / (inner_rows + 3.0);
    double max_sq_mm = std::floor(std::min(max_sq_w, max_sq_h) / px_per_mm);
    if (max_sq_mm >= 8.0 && square_mm > max_sq_mm) {
        square_mm = max_sq_mm;
    }

    std::string root = resolve_project_root();
    std::string calib_dir = root + "/calib_data";
    ensure_dir(calib_dir);

    if (out_png.empty()) {
        out_png = calib_dir + "/chessboard_12x9.png";
    }
    std::string meta_path = calib_dir + "/board_meta.txt";

    // High-DPI clean printable PNG (without footer text) + screen display image
    int print_sq_px = std::max(80, static_cast<int>(std::llround(square_mm * (300.0 / 25.4))));
    cv::Mat printable = build_checkerboard_image(inner_cols, inner_rows, print_sq_px, square_mm, 300.0 / 25.4, false);
    cv::imwrite(out_png, printable);
    save_board_meta(meta_path, inner_cols, inner_rows, square_mm);

    int sq_px = std::max(24, static_cast<int>(std::llround(square_mm * px_per_mm)));
    double actual_sq_mm = sq_px / px_per_mm;
    save_board_meta(meta_path, inner_cols, inner_rows, actual_sq_mm);

    std::printf("================================================================\n");
    std::printf("[Checkerboard] Saved printable PNG : %s\n", out_png.c_str());
    std::printf("[Checkerboard] Inner corners       : %d x %d (squares: %d x %d)\n",
                inner_cols, inner_rows, inner_cols + 1, inner_rows + 1);
    std::printf("[Checkerboard] On-screen square    : %.2f mm (%d px @ %.2f px/mm)\n",
                actual_sq_mm, sq_px, px_per_mm);
    std::printf("================================================================\n");
    std::fflush(stdout);

    if (no_gui) return 0;

    const std::string win_name = "OpenVINS Calibration Checkerboard (9x6)";
    cv::namedWindow(win_name, cv::WINDOW_AUTOSIZE);
    cv::Mat disp = build_checkerboard_image(inner_cols, inner_rows, sq_px, actual_sq_mm, px_per_mm, true);
    cv::imshow(win_name, disp);

#ifdef _WIN32
    HWND hwnd = FindWindowA(NULL, win_name.c_str());
    if (hwnd) {
        ShowWindow(hwnd, SW_RESTORE);
        SetForegroundWindow(hwnd);
    }
#endif

    bool fullscreen = false;
    while (true) {
        int key = cv::waitKey(30);
        if (key < 0) {
            if (cv::getWindowProperty(win_name, cv::WND_PROP_VISIBLE) < 1.0) break;
            continue;
        }
        key &= 0xFF;
        if (key == 'q' || key == 'Q' || key == 27) break;
        if (key == '+' || key == '=') {
            sq_px = std::min(sq_px + 6, static_cast<int>(std::min(max_sq_w, max_sq_h)));
            actual_sq_mm = sq_px / px_per_mm;
            save_board_meta(meta_path, inner_cols, inner_rows, actual_sq_mm);
            disp = build_checkerboard_image(inner_cols, inner_rows, sq_px, actual_sq_mm, px_per_mm, true);
            cv::imshow(win_name, disp);
            std::printf("[Checkerboard] Resized square -> %.2f mm (%d px)\n", actual_sq_mm, sq_px);
        } else if (key == '-' || key == '_') {
            sq_px = std::max(20, sq_px - 6);
            actual_sq_mm = sq_px / px_per_mm;
            save_board_meta(meta_path, inner_cols, inner_rows, actual_sq_mm);
            disp = build_checkerboard_image(inner_cols, inner_rows, sq_px, actual_sq_mm, px_per_mm, true);
            cv::imshow(win_name, disp);
            std::printf("[Checkerboard] Resized square -> %.2f mm (%d px)\n", actual_sq_mm, sq_px);
        } else if (key == 'f' || key == 'F') {
            fullscreen = !fullscreen;
            cv::destroyWindow(win_name);
            cv::namedWindow(win_name, fullscreen ? cv::WINDOW_NORMAL : cv::WINDOW_AUTOSIZE);
            if (fullscreen) {
                cv::setWindowProperty(win_name, cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
            }
            cv::imshow(win_name, disp);
        }
    }
    cv::destroyAllWindows();
    return 0;
}
