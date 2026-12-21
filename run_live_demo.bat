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

"build_win\ov_msckf\run_openvins_win.exe" --mode live --stereo --cam 1 --imu COM5 --baud 115200 %*
if errorlevel 1 pause
popd
