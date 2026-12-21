@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
set "PATH=C:\Program Files\Git\cmd;C:\msys64\ucrt64\bin;%PATH%"
set "PYTHONIOENCODING=utf-8"

echo [OpenVINS-GitHub] Starting incremental push to branch OpenVINS...

if exist "C:\msys64\ucrt64\bin\python.exe" (
    "C:\msys64\ucrt64\bin\python.exe" "tools\push_to_github.py" %*
) else (
    py -3 -V >nul 2>nul
    if not errorlevel 1 (
        py -3 "tools\push_to_github.py" %*
    ) else (
        python "tools\push_to_github.py" %*
    )
)

if errorlevel 1 (
    echo.
    echo [ERROR] Upload interrupted. Check messages above and re-run upload_to_github.bat to resume.
    pause
    popd
    exit /b 1
)

echo.
echo [DONE] Code and datasets pushed to GitHub branch OpenVINS (outputs logs excluded).
pause
popd
endlocal
