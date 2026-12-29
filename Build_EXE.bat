@echo off
chcp 65001 > nul
title بناء ملف تنفيذي ProjectCM_Measure (.exe)
cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist "%~dp0venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
)

echo [1/2] التحقق من PyInstaller...
"%PYTHON_EXE%" -m pip install pyinstaller
if errorlevel 1 (
    echo [X] فشل تثبيت PyInstaller.
    pause
    exit /b 1
)

echo [2/2] جاري حزم التطبيق في مجلد dist...
"%PYTHON_EXE%" -m PyInstaller --clean project_cm.spec
if errorlevel 1 (
    echo [X] فشل بناء الملف التنفيذي.
    pause
    exit /b 1
)

echo.
echo [✓] تم بناء الملف التنفيذي بنجاح في:
echo     dist\ProjectCM_Measure\ProjectCM_Measure.exe
pause
