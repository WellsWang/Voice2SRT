@echo off
setlocal
echo Setting up Voice2SRT development environment...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_dev_env.ps1" %*
set "EXITCODE=%ERRORLEVEL%"
echo.
if not "%EXITCODE%"=="0" (
    echo Development environment setup failed with exit code %EXITCODE%.
) else (
    echo Development environment setup finished.
)
pause
exit /b %EXITCODE%
