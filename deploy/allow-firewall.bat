@echo off
setlocal EnableExtensions
title tela - 放行防火墙入站端口

rem 以管理员身份运行一次即可：放行 tela serve 的 TCP 入站，供局域网访问。
rem   allow-firewall.bat        放行 8080
rem   allow-firewall.bat 9000   放行指定端口

net session >nul 2>&1
if errorlevel 1 (
  echo [ERROR] 需要管理员权限。
  echo         请右键本文件 -^> "以管理员身份运行"。
  echo.
  pause
  exit /b 1
)

set "PORT=%~1"
if not defined PORT set "PORT=8080"

netsh advfirewall firewall delete rule name="tela serve %PORT%" >nul 2>&1
netsh advfirewall firewall add rule name="tela serve %PORT%" dir=in action=allow protocol=TCP localport=%PORT% profile=private,domain
if errorlevel 1 (
  echo [ERROR] 规则添加失败。
) else (
  echo [ OK ] 已放行 TCP %PORT% 入站（专用网络 / 域网络）。
  echo        删除规则：netsh advfirewall firewall delete rule name="tela serve %PORT%"
)
echo.
pause
