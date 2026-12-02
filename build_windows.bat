@echo off
chcp 65001 >nul
setlocal
set "PATH=D:\qt\Tools\mingw730_64\bin;C:\Users\14163\miniconda3\envs\hfnet\Scripts;%~dp03rdparty\opencv-mingw64\x64\mingw\bin;%PATH%"

if not exist "%~dp0build_win" mkdir "%~dp0build_win"
cmake -S "%~dp0." -B "%~dp0build_win" -G "Ninja" ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_C_COMPILER="D:/qt/Tools/mingw730_64/bin/gcc.exe" ^
    -DCMAKE_CXX_COMPILER="D:/qt/Tools/mingw730_64/bin/g++.exe"
if errorlevel 1 exit /b 1

cmake --build "%~dp0build_win" --parallel 8
if errorlevel 1 exit /b 1

copy /Y "D:\qt\Tools\mingw730_64\bin\libstdc++-6.dll" "%~dp0build_win\ov_msckf\" >nul
copy /Y "D:\qt\Tools\mingw730_64\bin\libgcc_s_seh-1.dll" "%~dp0build_win\ov_msckf\" >nul
copy /Y "D:\qt\Tools\mingw730_64\bin\libwinpthread-1.dll" "%~dp0build_win\ov_msckf\" >nul
copy /Y "%~dp03rdparty\opencv-mingw64\x64\mingw\bin\libopencv_*.dll" "%~dp0build_win\ov_msckf\" >nul

echo [SUCCESS] Built self-contained Windows executables in: %~dp0build_win\ov_msckf\
