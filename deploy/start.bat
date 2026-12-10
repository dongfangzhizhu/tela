@echo off
setlocal EnableExtensions
title tela serve - MiniMax H3 native

rem =====================================================================
rem  tela 一键启动脚本 / one-click launcher
rem
rem  用法 / usage:
rem    start.bat                     监听 0.0.0.0:8080（局域网可访问）
rem    start.bat 192.168.1.10:9000   自定义监听地址（第一个参数）
rem    start.bat 0.0.0.0:8080 --api-key mykey --device 0
rem                                 第一个参数为 host:port，其余参数原样透传给 tela serve
rem    start.bat doctor              透传子命令（doctor / help / version）
rem
rem  环境变量 / env:
rem    TELA_LISTEN      默认监听地址（被第一个参数覆盖）
rem    TELA_CHECKPOINT  默认 checkpoint 文件名
rem    TELA_API_KEY     设置后 /v1/* 需要鉴权
rem    TELA_NO_BROWSER  设为 1 则启动时不自动打开浏览器
rem =====================================================================

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

if not exist "%ROOT%\tela.exe" (
  echo [ERROR] 未找到 tela.exe，请确认脚本与 tela.exe 在同一目录：
  echo         %ROOT%
  echo.
  pause
  exit /b 1
)

set "TELA_MODELS=%ROOT%\models"
set "TELA_OUTPUT_DIR=%ROOT%\output"
set "TELA_CACHE=%ROOT%\cache"
if not exist "%TELA_OUTPUT_DIR%" md "%TELA_OUTPUT_DIR%" >nul 2>&1
if not exist "%TELA_CACHE%" md "%TELA_CACHE%" >nul 2>&1

rem ---- 子命令透传 ----
set "FIRST=%~1"
if /i "%FIRST%"=="doctor"  goto passthrough
if /i "%FIRST%"=="help"    goto passthrough
if /i "%FIRST%"=="--help"  goto passthrough
if /i "%FIRST%"=="-h"      goto passthrough
if /i "%FIRST%"=="version" goto passthrough

rem ---- 监听地址：第一个非 - 开头的参数 > TELA_LISTEN > 0.0.0.0:8080 ----
set "LISTEN="
set "EXTRA="
set "HASKEY="
:args
if "%~1"=="" goto args_done
set "A=%~1"
if defined LISTEN goto keep
if "%A:~0,1%"=="-" goto keep
set "LISTEN=%A%"
shift
goto args
:keep
set "A=%~1"
if /i "%A%"=="--api-key" set "HASKEY=1"
if /i "%A%"=="--api-key-file" set "HASKEY=1"
set "EXTRA=%EXTRA% %1"
shift
goto args
:args_done
if not defined LISTEN if defined TELA_LISTEN set "LISTEN=%TELA_LISTEN%"
if not defined LISTEN set "LISTEN=0.0.0.0:8080"

rem ---- checkpoint：TELA_CHECKPOINT > 内置默认 > models\diffusion_models 下第一个 ----
set "CKPT=%TELA_CHECKPOINT%"
if not defined CKPT set "CKPT=minimax_h3_ref2va_pruned_int8_convrot.safetensors"
if not exist "%ROOT%\models\diffusion_models\%CKPT%" if not exist "%CKPT%" (
  set "FOUND="
  for %%F in ("%ROOT%\models\diffusion_models\*.safetensors") do (
    if not defined FOUND (set "FOUND=1" & set "CKPT=%%~nxF")
  )
)

rem ---- codec ref LoRA：存在则默认挂载，WebUI 的 codec 开关才可用 ----
set "LORA_ARG="
if exist "%ROOT%\models\loras\codecopsd_minimax_h3_ref2va.safetensors" set "LORA_ARG=--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref"

rem ---- 拆出 host / port，便于打印访问地址 ----
set "HOSTPART=%LISTEN%"
set "PORTPART=8080"
for /f "tokens=1,2 delims=:" %%a in ("%LISTEN%") do (
  set "HOSTPART=%%a"
  if not "%%b"=="" set "PORTPART=%%b"
)
set "LOCALHOST=127.0.0.1"
if not "%HOSTPART%"=="0.0.0.0" set "LOCALHOST=%HOSTPART%"

rem ---- 局域网 IPv4（拿不到就跳过，不影响启动） ----
set "LANIP="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "$ip=''; foreach($c in Get-NetIPConfiguration){ if($c.IPv4DefaultGateway -and $c.IPv4Address){ $ip=@($c.IPv4Address.IPAddress)[0]; break } }; $ip" 2^>nul`) do set "LANIP=%%i"

echo ======================================================================
echo  tela serve  -  MiniMax H3 native   (codec 默认启用)
echo ----------------------------------------------------------------------
echo  目录    : %ROOT%
echo  权重    : %TELA_MODELS%
echo  监听    : %LISTEN%
echo  检查点  : %CKPT%
if defined LORA_ARG echo  codec   : 已挂载 ref LoRA
if not defined LORA_ARG echo  codec   : 未找到 loras\codecopsd_minimax_h3_ref2va.safetensors
echo ----------------------------------------------------------------------
echo  本机    : http://%LOCALHOST%:%PORTPART%/
if defined LANIP echo  局域网  : http://%LANIP%:%PORTPART%/
if not defined LANIP echo  局域网  : http://^<本机IP^>:%PORTPART%/   (ipconfig 查看 IPv4)
if not defined HASKEY if not defined TELA_API_KEY echo  鉴权    : 未启用 API Key（同网段任何人都能提交渲染任务）
echo ======================================================================
echo.

if not defined TELA_NO_BROWSER start "" "http://%LOCALHOST%:%PORTPART%/"

"%ROOT%\tela.exe" serve --listen %LISTEN% --checkpoint "%CKPT%" %LORA_ARG% %EXTRA%
set "RC=%ERRORLEVEL%"

echo.
echo tela 已退出，返回码 %RC%。
pause
exit /b %RC%

:passthrough
"%ROOT%\tela.exe" %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
