@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto run_app

echo ============================================================
echo   Setup Pertama Kali - Kurasi Foto
echo ============================================================
echo Virtual environment (.venv) belum ditemukan.
echo Menyiapkan environment dan memasang dependensi (butuh internet)...
echo.

set "PY_CMD="
where python >nul 2>&1
if %ERRORLEVEL%==0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if %ERRORLEVEL%==0 set "PY_CMD=py -3"
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3.10+ tidak ditemukan di PATH.
    echo Unduh Python di https://www.python.org/downloads/
    echo Pastikan mencentang opsi "Add python.exe to PATH" saat instalasi.
    echo.
    pause
    exit /b 1
)

echo [1/2] Membuat virtual environment (.venv)...
%PY_CMD% -m venv .venv
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Gagal membuat .venv. Pastikan Python 3.10+ terpasang dengan benar.
    pause
    exit /b 1
)

echo [2/2] Memasang paket dari requirements.txt...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Gagal memasang dependensi. Periksa koneksi internet lalu jalankan ulang run_app.bat.
    pause
    exit /b 1
)

echo.
echo Setup selesai! Menjalankan aplikasi...
echo.

:run_app
".venv\Scripts\python.exe" app.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Aplikasi berhenti dengan error.
    pause
)
endlocal
