@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_auto.ps1" %*
set "setup_result=%ERRORLEVEL%"
echo.
if not "%setup_result%"=="0" echo Cai dat chua hoan tat. Xem thong bao loi o tren.
pause
exit /b %setup_result%
