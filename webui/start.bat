@echo off
rem Start the tela WebUI (engine must already be running: tela.bat serve).
setlocal
set "ROOT=%~dp0"
set "TELA_SERVER=%TELA_SERVER%"
if "%TELA_SERVER%"=="" set "TELA_SERVER=http://127.0.0.1:8765"
python "%ROOT%server.py" --port 8770 --tela "%TELA_SERVER%" %*
