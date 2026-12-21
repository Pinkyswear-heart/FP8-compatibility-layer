@echo off
cd /d "%~dp0"
python -I gui_switcher.py
if errorlevel 1 pause
