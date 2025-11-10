@echo off
cd /d %~dp0
call venv\Scripts\activate.bat
echo.
echo ================================
echo    RRS MVP - LAUNCHING...
echo ================================
echo.
streamlit run src\streamlit_app.py
pause