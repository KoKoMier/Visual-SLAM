@echo off
setlocal
cd /d "%~dp0"
set "PATH=C:\msys64\ucrt64\bin;%PATH%"

echo [1/4] Syncing camera-IMU parameter lock in ov_msckf\src\run_openvins_win.cpp ...
python tools\apply_104927_param_patch.py 2>nul || py -3 tools\apply_104927_param_patch.py

echo [2/4] Unconditionally compiling latest C++ fixes -> build_win\ov_msckf\run_openvins_win.exe ...
cmake --build "build_win" --target run_openvins_win --parallel 8
if errorlevel 1 (
    echo [ERROR] Build failed! Please check compiler messages above.
    pause
    exit /b 1
)

echo [3/4] Running headless replay benchmark on rec_20261220_104927_stereo_imu ...
".\build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "datasets\recorded\rec_20261220_104927_stereo_imu\mav0" --stereo --headless --tag replay_zero_rot_jump_104927
if errorlevel 1 (
    echo [ERROR] Headless replay failed!
    pause
    exit /b 1
)

echo [4/4] Printing Before vs After Drift & Rotation Stability Table ...
python tools\compare_104927_runs.py 2>nul || py -3 tools\compare_104927_runs.py
pause
endlocal
