@echo off
setlocal
cd /d "%~dp0"

if exist "%~dp0venv\Scripts\python.exe" (
    set "FERIA_PYTHON=%~dp0venv\Scripts\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "FERIA_PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
    set "FERIA_PYTHON=python"
)

"%FERIA_PYTHON%" "%~dp0feria_iniciar.py"
if errorlevel 1 (
    echo.
    echo EcoSort Feria no pudo iniciarse. Revisa el mensaje anterior.
    pause
)
endlocal
