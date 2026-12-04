@echo off
title Wintermute Chat
cd /d "D:\Wintermute\app"
"D:\Wintermute\app\.venv\Scripts\python.exe" cli.py chat
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Wintermute Chat exited with error %ERRORLEVEL%.
    pause
)
