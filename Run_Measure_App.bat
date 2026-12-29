@echo off
chcp 65001 > nul
title قياس الأدوات بالمسطرة
cd /d "%~dp0"

set "PYTHON_EXE="
if exist "%~dp0venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    python --version > nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=python"
    )
)

if not defined PYTHON_EXE (
    echo [X] لم يتم العثور على بيئة Python. ثبّت Python 3.10+ وأعد المحاولة.
    pause
    exit /b 1
)

"%PYTHON_EXE%" main.py
if errorlevel 1 (
    echo.
    echo [!] تعذر تشغيل التطبيق. تأكد من تثبيت المتطلبات: pip install -r requirements.txt
    pause
)
