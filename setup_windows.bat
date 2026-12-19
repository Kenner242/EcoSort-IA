@echo off
REM Instalacion en Windows: crea el entorno virtual e instala dependencias.
REM Requiere Python 3.10+ instalado (marcar "Add Python to PATH").
cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: no se encontro Python. Instala Python 3.10 o superior y activalo en PATH.
    pause
    exit /b 1
)

python -c "import sys; raise SystemExit(0 if (sys.version_info.major, sys.version_info.minor) >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 (
    echo ERROR: se requiere Python 3.10 o superior.
    pause
    exit /b 1
)

python -m venv venv
if errorlevel 1 (echo ERROR: no se pudo crear el venv. Instala Python 3.10+ & exit /b 1)
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: no se pudo activar el entorno virtual.
    pause
    exit /b 1
)
python -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: no se pudo actualizar pip.
    pause
    exit /b 1
)
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: no se pudieron instalar las dependencias.
    pause
    exit /b 1
)
echo.
echo Listo. En VS Code: Ctrl+Shift+P ^> "Python: Select Interpreter" ^> venv
echo Luego prueba: python -m pytest -q
echo Luego ejecuta: streamlit run app.py
pause
