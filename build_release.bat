@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 >nul
if errorlevel 1 exit /b 1
cmake -S "%~dp0native" -B "%~dp0build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DTELA_TESTS=ON -DTELA_CODEC_GAZER_ROOT=C:/Users/Administrator/.cache/tela/codec_gazer
if errorlevel 1 exit /b 1
if "%1"=="" (set TARGETS=tela-cli) else (set TARGETS=%*)
cmake --build "%~dp0build" --target %TARGETS%
exit /b %ERRORLEVEL%
