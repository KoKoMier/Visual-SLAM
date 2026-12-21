@echo off
chcp 65001 >nul
setlocal
set "PATH=C:\msys64\ucrt64\bin;%PATH%"
cmake --build "%~dp0build_win" --target run_openvins_win --parallel 8
if errorlevel 1 exit /b 1
"%~dp0build_win\ov_msckf\run_openvins_win.exe" --mode euroc --path "%~dp0datasets\EuRoC_MH_01_easy\mav0" %*
