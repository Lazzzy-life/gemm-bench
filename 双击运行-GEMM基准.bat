@echo off
chcp 65001 >nul
cd /d "%~dp0"
title FP16 GEMM Benchmark

if not exist "%~dp0run-auto.ps1" (
    echo run-auto.ps1 not found. Keep it in the same folder as this .bat file.
    pause
    exit /b 1
)

echo Starting FP16 GEMM benchmark...
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-auto.ps1"

echo.
pause
