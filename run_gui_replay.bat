@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
set "PATH=C:\msys64\ucrt64\bin;%PATH%"
if exist "C:\msys64\ucrt64\share\qt6\plugins\platforms\qwindows.dll" (
    set "QT_PLUGIN_PATH=C:\msys64\ucrt64\share\qt6\plugins"
    set "QT_QPA_PLATFORM_PLUGIN_PATH=C:\msys64\ucrt64\share\qt6\plugins\platforms"
) else if exist "C:\msys64\ucrt64\lib\qt6\plugins\platforms\qwindows.dll" (
    set "QT_PLUGIN_PATH=C:\msys64\ucrt64\lib\qt6\plugins"
    set "QT_QPA_PLATFORM_PLUGIN_PATH=C:\msys64\ucrt64\lib\qt6\plugins\platforms"
)

if not exist "build_win\CMakeCache.txt" (
    call "build_windows.bat"
    if errorlevel 1 (
        pause
        popd
        exit /b 1
    )
) else (
    echo [OpenVINS-Build] Incrementally compiling latest run_openvins_win.exe...
    cmake --build "build_win" --target run_openvins_win --parallel 8
    if errorlevel 1 (
        echo [ERROR] Compilation failed! Please check compiler output above.
        pause
        popd
        exit /b 1
    )
)

python tools\deploy_win_dlls.py 2>nul || py -3 tools\deploy_win_dlls.py
if exist "build_win\ov_msckf\platforms\qwindows.dll" (
    set "QT_PLUGIN_PATH=%CD%\build_win\ov_msckf"
    set "QT_QPA_PLATFORM_PLUGIN_PATH=%CD%\build_win\ov_msckf\platforms"
)

set "ARG1=%~1"
if "%ARG1%"=="" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode replay --stereo --realtime --hold_on_finish
    goto :done
)

if /i "%ARG1%"=="euroc" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode euroc --path "datasets\EuRoC_MH_01_easy\mav0" --stereo --realtime --hold_on_finish %2 %3 %4 %5
    goto :done
)
if exist "datasets\%ARG1%\mav0\state_groundtruth_estimate0\data.csv" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode euroc --path "datasets\%ARG1%\mav0" --stereo --realtime --hold_on_finish %2 %3 %4 %5
    goto :done
)
if exist "%ARG1%\mav0\state_groundtruth_estimate0\data.csv" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode euroc --path "%ARG1%\mav0" --stereo --realtime --hold_on_finish %2 %3 %4 %5
    goto :done
)
if exist "%ARG1%\state_groundtruth_estimate0\data.csv" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode euroc --path "%ARG1%" --stereo --realtime --hold_on_finish %2 %3 %4 %5
    goto :done
)

if exist "datasets\recorded\%ARG1%\mav0\cam0\data.csv" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "datasets\recorded\%ARG1%\mav0" --stereo --realtime --hold_on_finish --tag "replay_%ARG1%" %2 %3 %4 %5
    goto :done
)
if exist "%ARG1%\mav0\cam0\data.csv" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "%ARG1%\mav0" --stereo --realtime --hold_on_finish --tag "replay_%~nx1" %2 %3 %4 %5
    goto :done
)
if exist "%ARG1%\cam0\data.csv" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode replay --path "%ARG1%" --stereo --realtime --hold_on_finish --tag "replay_%~nx1" %2 %3 %4 %5
    goto :done
)

if "%ARG1:~0,1%"=="-" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode replay --stereo --realtime --hold_on_finish %*
    goto :done
)

echo [ERROR] Dataset "%ARG1%" not found!
echo Available datasets:
echo   1. rec_20261220_104927_stereo_imu
echo   2. rec_20261220_122056_stereo_imu
echo   3. rec_20261226_163030_stereo_imu
echo   4. EuRoC_MH_01_easy [Official ETH Zurich EuRoC MAV dataset]
pause
popd
exit /b 1

:done
if errorlevel 1 pause
popd
endlocal
