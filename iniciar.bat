@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo No se encontro el entorno virtual en .venv
    echo Crealo con: python -m venv .venv  y luego: .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo Iniciando Sentinel SST...
start "Sentinel SST" /min ".venv\Scripts\python.exe" run.py

echo Esperando a que el servidor arranque...
timeout /t 4 /nobreak >nul

start "" "http://localhost:5000"

echo.
echo Sentinel SST corriendo en http://localhost:5000
echo (la ventana "Sentinel SST" minimizada es el servidor: cierrala para apagarlo)
echo.
pause
