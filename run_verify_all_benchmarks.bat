@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
set "PATH=C:\msys64\ucrt64\bin;%PATH%"

echo ======================================================================
echo [1/6] Incrementally compiling run_openvins_win.exe ...
echo ======================================================================
cmake --build "build_win" --target run_openvins_win --parallel 8
if errorlevel 1 (
    echo [ERROR] Compilation failed!
    pause
    popd
    exit /b 1
)
python tools\deploy_win_dlls.py 2>nul || py -3 tools\deploy_win_dlls.py
if exist "build_win\ov_msckf\platforms\qwindows.dll" (
    set "QT_PLUGIN_PATH=%CD%\build_win\ov_msckf"
    set "QT_QPA_PLATFORM_PLUGIN_PATH=%CD%\build_win\ov_msckf\platforms"
)

echo.
echo ======================================================================
echo [2/6] Running Pure Yaw/Pitch Rotation Self-Test (rotation_test) ...
echo ======================================================================
"build_win\ov_msckf\run_openvins_win.exe" --mode rotation_test

echo.
echo ======================================================================
echo [3/6] Running Official EuRoC_MH_01_easy Stereo+IMU Benchmark ...
echo ======================================================================
"build_win\ov_msckf\run_openvins_win.exe" --mode euroc --path "datasets\EuRoC_MH_01_easy\mav0" --stereo --fast --headless --tag "verify_stride3_euroc"

echo.
echo ======================================================================
echo [4/6] Running Recorded Dataset rec_20261220_104927_stereo_imu ...
echo ======================================================================
"build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "datasets\recorded\rec_20261220_104927_stereo_imu\mav0" --stereo --fast --headless --tag "verify_stride3_104927"

echo.
echo ======================================================================
echo [5/6] Running Recorded Dataset rec_20261220_122056_stereo_imu ...
echo ======================================================================
"build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "datasets\recorded\rec_20261220_122056_stereo_imu\mav0" --stereo --fast --headless --tag "verify_stride3_122056"

echo.
echo ======================================================================
echo [6/6] Running SE(3) B-Spline Simulation (udel_gore 226m) ...
echo ======================================================================
"build_win\ov_msckf\run_openvins_win.exe" --mode sim --stereo --fast --headless --tag "verify_stride3_sim"

echo.
echo ======================================================================
echo [ALL DONE] Latest summaries appended to outputs\blackbox_logs\history_index.jsonl
echo Launching GUI replay for rec_20261220_122056_stereo_imu ...
echo ======================================================================
"build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "datasets\recorded\rec_20261220_122056_stereo_imu\mav0" --stereo --realtime --hold_on_finish --tag "gui_stride3_122056"

popd
endlocal
