@echo off
setlocal EnableExtensions EnableDelayedExpansion
title tela 统一工作台 - 控制台 / 导演工作台 / Tela Studio (端口 8080)
cd /d "%~dp0"
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

rem ============================================================
rem  tela 统一工作台 一键启动脚本（不修改 start_singularity.bat）
rem
rem  浏览器只访问一个入口端口（默认 8080，可用 WORKBENCH_PORT 或 --port 覆盖）:
rem    统一外壳     http://127.0.0.1:8080/
rem    控制台       http://127.0.0.1:8080/console
rem    导演工作台   http://127.0.0.1:8080/desk/
rem    Tela Studio  http://127.0.0.1:8080/studio
rem
rem  内部进程（均不额外开放给局域网）:
rem    - 唯一 Python FastAPI 后端：监听 0.0.0.0:8080（入口端口）
rem    - tela.exe serve 推理引擎：仅监听 127.0.0.1:8081（入口端口 + 1）
rem    - 导演工作台 Node 处理器：只走 Windows 命名管道，不监听任何 TCP 端口
rem
rem  用法:
rem    start_workbench.bat                 一键启动（默认自动打开浏览器）
rem    start_workbench.bat --no-browser    不自动打开浏览器
rem    start_workbench.bat --port 8088     临时改用其它入口端口
rem
rem  注意:
rem    - 8080 同一时间只能被一个程序监听。若旧的 start_singularity.bat 实例仍在
rem      运行（占用 8080 端口和显存），请先关闭它，再运行本脚本。
rem    - 可覆盖的环境变量:
rem        WORKBENCH_PORT / WORKBENCH_HOST / WORKBENCH_ENGINE_PORT
rem        WORKBENCH_START_ENGINE=0   不自动拉起内置引擎（使用已有外部引擎）
rem        WORKBENCH_DATA_DIR / WORKBENCH_DESK_DATA / WORKBENCH_NO_BROWSER=1
rem        WORKBENCH_STUDIO_ROOT / WORKBENCH_DESK_ROOT / WORKBENCH_TELA_ROOT
rem ============================================================

set "PY=C:/Users/Administrator/miniconda3/python.exe"
if not exist "%PY%" (
  set "PY="
  for /f "delims=" %%P in ('where python 2^>nul') do (
    if not defined PY (
      echo "%%~P" | findstr /i /c:"WindowsApps" >nul || set "PY=%%~P"
    )
  )
)
if not defined PY (
  echo [ERROR] 未找到 Python，请确认已安装 C:/Users/Administrator/miniconda3/python.exe
  pause
  exit /b 1
)

set "REPO=D:/AI/convert/minimaxnative"
if not exist "%REPO%\webui\workbench\__main__.py" (
  echo [ERROR] 未找到统一工作台后端代码: %REPO%\webui\workbench
  pause
  exit /b 1
)

if not defined WORKBENCH_STUDIO_ROOT set "WORKBENCH_STUDIO_ROOT=D:/AI/convert/workbench_integrations/tela-studio"
if not defined WORKBENCH_DESK_ROOT   set "WORKBENCH_DESK_ROOT=D:/AI/convert/workbench_integrations/h3-director-desk"
if not defined WORKBENCH_TELA_ROOT   set "WORKBENCH_TELA_ROOT=%ROOT%"
if not defined WORKBENCH_DATA_DIR    set "WORKBENCH_DATA_DIR=%ROOT%\workbench_data"
if not defined WORKBENCH_HOST        set "WORKBENCH_HOST=0.0.0.0"
if not defined WORKBENCH_PORT        set "WORKBENCH_PORT=8080"
if not defined WORKBENCH_ENGINE_CHECKPOINT set "WORKBENCH_ENGINE_CHECKPOINT=Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"

if not exist "%WORKBENCH_STUDIO_ROOT%\studio\app.py" (
  echo [ERROR] 未找到 Tela Studio 源码目录: %WORKBENCH_STUDIO_ROOT%
  pause
  exit /b 1
)
if not exist "%WORKBENCH_DESK_ROOT%\dist\index.html" (
  echo [ERROR] 未找到导演工作台构建产物: %WORKBENCH_DESK_ROOT%\dist
  pause
  exit /b 1
)

if not defined PYTHONPATH (
  set "PYTHONPATH=%REPO%;%WORKBENCH_STUDIO_ROOT%"
) else (
  set "PYTHONPATH=%REPO%;%WORKBENCH_STUDIO_ROOT%;%PYTHONPATH%"
)
set "PYTHONUTF8=1"

echo ======================================================================
echo  tela 统一工作台
echo  入口端口 : %WORKBENCH_PORT%（默认，可用 --port 覆盖）   监听地址: %WORKBENCH_HOST%
echo  内部引擎 : 127.0.0.1 回环端口（默认 入口端口+1）
echo  Studio   : %WORKBENCH_STUDIO_ROOT%
echo  导演工作台: %WORKBENCH_DESK_ROOT%
echo  数据目录 : %WORKBENCH_DATA_DIR%
echo ======================================================================
echo.

"%PY%" -m webui.workbench %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo [ERROR] 统一工作台异常退出，返回码 %RC%（详见上方日志或 %WORKBENCH_DATA_DIR%\logs）
if not defined WORKBENCH_NO_PAUSE pause
exit /b %RC%
