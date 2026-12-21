@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
set "PATH=C:\msys64\ucrt64\bin;%PATH%"

echo ======================================================================
echo [1/3] Incrementally compiling All 7 Anti-Jump + CalibDt Fixes...
echo ======================================================================
cmake --build "build_win" --target run_openvins_win --parallel 8
if errorlevel 1 (
    echo [ERROR] Compilation failed! Please check compiler output above.
    pause
    popd
    exit /b 1
)

echo.
echo ======================================================================
echo [2/3] Fast Headless Replay on rec_20261220_122056_stereo_imu (1856 frms)
echo ======================================================================
"build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "datasets\recorded\rec_20261220_122056_stereo_imu\mav0" --stereo --fast --headless --tag replay_rot7fixes_122056
if errorlevel 1 (
    echo [ERROR] Replay 122056 exited with an error.
    pause
    popd
    exit /b 1
)

echo.
echo ======================================================================
echo [3/3] Regression Check Replay on rec_20261220_104927_stereo_imu (898 frms)
echo ======================================================================
"build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "datasets\recorded\rec_20261220_104927_stereo_imu\mav0" --stereo --fast --headless --tag replay_rot7fixes_104927
if errorlevel 1 (
    echo [ERROR] Replay 104927 exited with an error.
    pause
    popd
    exit /b 1
)

echo.
echo [DONE] Both 122056 and 104927 replay blackbox logs generated under outputs\blackbox_logs\!
popd
