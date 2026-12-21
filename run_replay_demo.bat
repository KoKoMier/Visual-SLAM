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

python tools\apply_104927_param_patch.py 2>nul || py -3 tools\apply_104927_param_patch.py

echo [OpenVINS-Build] Incrementally compiling latest run_openvins_win.exe...
cmake --build "build_win" --target run_openvins_win --parallel 8
if errorlevel 1 (
    echo [ERROR] Compilation failed! Please check compiler output above.
    pause
    popd
    exit /b 1
)

python tools\deploy_win_dlls.py 2>nul || py -3 tools\deploy_win_dlls.py
if exist "build_win\ov_msckf\platforms\qwindows.dll" (
    set "QT_PLUGIN_PATH=%CD%\build_win\ov_msckf"
    set "QT_QPA_PLATFORM_PLUGIN_PATH=%CD%\build_win\ov_msckf\platforms"
)

echo [OpenVINS-Replay] Replaying recorded Stereo Camera + 200Hz IMU dataset through OpenVINS...
if "%~1"=="" (
    "build_win\ov_msckf\run_openvins_win.exe" --mode replay --stereo --realtime
) else (
    "build_win\ov_msckf\run_openvins_win.exe" --mode replay --stereo --realtime %*
)
if errorlevel 1 pause
popd
endlocal
