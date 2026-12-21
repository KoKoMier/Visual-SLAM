@echo off
chcp 65001 >nul
setlocal
set "MSYS_UCRT64=C:\msys64\ucrt64"
set "PATH=%MSYS_UCRT64%\bin;%PATH%"

if not exist "%~dp0build_win" mkdir "%~dp0build_win"
cmake -S "%~dp0." -B "%~dp0build_win" -G "Ninja" ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_C_COMPILER="%MSYS_UCRT64%/bin/gcc.exe" ^
    -DCMAKE_CXX_COMPILER="%MSYS_UCRT64%/bin/g++.exe"
if errorlevel 1 exit /b 1

cmake --build "%~dp0build_win" --parallel 8
if errorlevel 1 exit /b 1

echo [SUCCESS] Built Windows executables in: %~dp0build_win\ov_msckf\
