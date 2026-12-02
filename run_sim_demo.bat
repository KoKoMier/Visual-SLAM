@echo off
chcp 65001 >nul
setlocal
"%~dp0build_win\ov_msckf\run_openvins_win.exe" --mode sim %*
