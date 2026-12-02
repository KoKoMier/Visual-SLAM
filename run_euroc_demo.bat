@echo off
chcp 65001 >nul
setlocal
"%~dp0build_win\ov_msckf\run_openvins_win.exe" --mode euroc --path "C:\Users\14163\Desktop\视觉slam\data\EuRoC_MH_01_easy\mav0" %*
