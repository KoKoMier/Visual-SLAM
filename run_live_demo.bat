@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
"build_win\ov_msckf\run_openvins_win.exe" --mode live --stereo --cam 1 --imu COM5 --baud 115200 %*
if errorlevel 1 pause
popd
