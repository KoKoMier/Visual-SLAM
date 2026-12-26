@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
set "PATH=C:\msys64\ucrt64\bin;%PATH%"

echo [OpenVINS-Build] Incrementally compiling latest run_openvins_win.exe...
cmake --build "build_win" --target run_openvins_win --parallel 8
if errorlevel 1 (
    echo [ERROR] Compilation failed! Please check compiler output above.
    pause
    popd
    exit /b 1
)

echo [OpenVINS-Record] Starting Stereo Camera + 200Hz WitMotion IMU Recorder...
echo                   Press SPACE in window to Pause/Resume, or 'q' / ESC to Stop and Save.
"build_win\ov_msckf\run_openvins_win.exe" --mode record --stereo --cam 1 --imu COM6 --baud 115200 %*
if errorlevel 1 pause
popd
