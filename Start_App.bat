@echo off
title SIH26153 Network Attack Alarm
cd /d "%~dp0"
echo Starting the app. Your browser will open in a few seconds.
echo Keep this window open while you use the app. Close it to stop the app.
echo.
venv\Scripts\python.exe -m streamlit run app\main_app.py
echo.
echo The app has stopped. Press any key to close this window.
pause >nul
