@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 >nul
if errorlevel 1 (
  echo vcvars failed
  exit /b 1
)
cmake --build "%~dp0build" --target %* -j 8
exit /b %ERRORLEVEL%
