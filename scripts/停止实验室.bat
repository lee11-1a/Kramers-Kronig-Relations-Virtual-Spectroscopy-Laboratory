@echo off
title 停止实验室

echo.
echo ========================================
echo    正在停止实验室服务...
echo ========================================
echo.

:: 按窗口标题关闭(cmd /k 包裹的启动窗口)
taskkill /f /t /fi "WINDOWTITLE eq KK-Web*" >nul 2>&1

:: 按端口关闭(/t 连同子进程一起杀,避免 reloader 孤儿进程)
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5050.*LISTENING" 2^>nul') do (
    taskkill /f /t /pid %%a >nul 2>&1
)

:: 复查,必要时补一次
timeout /t 1 /nobreak >nul
netstat -ano | findstr ":5050.*LISTENING" >nul 2>&1
if %errorlevel% neq 0 goto stopped

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5050.*LISTENING" 2^>nul') do (
    taskkill /f /t /pid %%a >nul 2>&1
)
timeout /t 1 /nobreak >nul
netstat -ano | findstr ":5050.*LISTENING" >nul 2>&1
if %errorlevel% neq 0 goto stopped

echo [失败] 5050 端口仍被占用,请手动检查该进程:
netstat -ano | findstr ":5050.*LISTENING"
echo.
timeout /t 2 /nobreak >nul
exit /b 1

:stopped
echo [完成] 服务已停止,5050 端口已释放。
echo.
timeout /t 2 /nobreak >nul
exit /b 0
