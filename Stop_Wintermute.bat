@echo off
title Stop Wintermute Stack
powershell -NoProfile -ExecutionPolicy Bypass -File "D:\Wintermute\app\wintermute_stack.ps1" -Action stop
echo.
pause
