@echo off
chcp 65001 >nul
title 虚拟光谱实验室 - 公网隧道

echo.
echo ╔══════════════════════════════════════╗
echo ║     🌐 启动公网隧道 (ngrok)         ║
echo ╚══════════════════════════════════════╝
echo.

cd /d "%~dp0"

echo [1/2] 检查本地服务...
curl -s -o nul http://127.0.0.1:5050/
if errorlevel 1 (
    echo   ❌ 本地服务未启动，请先运行 "启动实验室.bat"
    echo.
    pause
    exit /b 1
)
echo   ✅ 本地服务运行中

echo [2/2] 启动隧道...
echo   等待 ngrok 连接...
echo.
python -c "from pyngrok import ngrok; t = ngrok.connect(5050, 'http'); print(f'\n  🌐 公网地址: {t.public_url}\n  📋 复制上面地址分享给别人即可\n'); input('  按 Enter 关闭隧道...')"

echo.
echo 隧道已断开。
timeout /t 2 /nobreak >nul
