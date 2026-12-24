@echo off
setlocal
net session >nul 2>&1
if errorlevel 1 (
  echo Requesting administrator privileges ^(UAC prompt^)...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b 0
)
echo Registering Windows scheduled task: MinimaxNative_ModelSetup_1900 ^(daily 19:00^)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0register_model_setup_task.ps1"
echo.
type "%~dp0workbench_data\model_setup\task_register_result.txt" 2>nul
echo.
pause
