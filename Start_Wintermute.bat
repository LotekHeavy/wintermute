@echo off
title Wintermute Stack
powershell -NoProfile -ExecutionPolicy Bypass -File "D:\Wintermute\app\wintermute_stack.ps1" -Action start
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Wintermute exited with error %ERRORLEVEL%.
    pause
)
