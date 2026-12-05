@echo off
title 虚拟光谱实验室

:: Python 路径(优先固定路径,找不到则回退 PATH 中的 python)
set "PYTHON=C:\Users\aaa23\AppData\Local\Programs\Python\Python312\python.exe"
if not exist "%PYTHON%" (
    echo [提示] 未找到默认 Python 路径,尝试使用 PATH 中的 python...
    set "PYTHON=python"
)

echo.
echo ========================================
echo    虚拟光谱实验室 启动中...
echo ========================================
echo.

cd /d "%~dp0.."

:: ---- 先检查 5050 端口,避免重复启动/端口冲突 ----
:check_port
netstat -ano | findstr ":5050.*LISTENING" >nul 2>&1
if %errorlevel% neq 0 goto do_start
echo [提示] 检测到 5050 端口已有服务,确认是否为本实验室...
powershell -Command "try { $r=(Invoke-WebRequest -Uri http://127.0.0.1:5050/ -TimeoutSec 2 -UseBasicParsing).Content; if ($r -match '光谱实验室') { exit 0 } else { exit 2 } } catch { exit 1 }" >nul 2>&1
if %errorlevel% equ 0 goto already_running
echo.
echo     [错误] 5050 端口被其他程序占用,无法启动。
echo     请先运行「停止实验室.bat」,或改用其他端口。
echo.
pause
exit /b 1

:already_running
echo.
echo     实验室服务已在运行,直接打开页面。
echo     如需重启服务,请先双击「停止实验室.bat」。
echo.
start http://127.0.0.1:5050
timeout /t 3 /nobreak >nul
exit /b 0

:do_start
echo [1/3] 启动 Web 服务...
:: 用 cmd /k 包裹:服务崩溃时窗口保留,可直接看到报错
start "KK-Web服务" /min cmd /k ""%PYTHON%" kk_analyzer_web\app.py"

echo [2/3] 等待服务就绪...
echo.
set /a count=0

:waitloop
timeout /t 1 /nobreak >nul
set /a count+=1
powershell -Command "& { try { Invoke-WebRequest -Uri http://127.0.0.1:5050/ -TimeoutSec 2 -UseBasicParsing | Out-Null; exit 0 } catch { exit 1 } }" >nul 2>&1
if %errorlevel% equ 0 goto ready
if %count% lss 20 goto waitloop

echo     [错误] 启动超时,服务未能就绪。
echo     请查看最小化的「KK-Web服务」窗口中的报错信息。
echo.
pause
exit /b 1

:ready
echo     服务就绪!
echo.
echo [3/3] 打开浏览器...
start http://127.0.0.1:5050

echo.
echo ========================================
echo    实验室已启动!
echo    本地: http://127.0.0.1:5050
echo    关闭本窗口不影响服务
echo    双击「停止实验室.bat」可关闭服务
echo ========================================
echo.
timeout /t 2 /nobreak >nul
exit /b 0
