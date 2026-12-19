#!/usr/bin/env bash
# Instalación en macOS/Linux: crea el entorno virtual e instala dependencias.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "ERROR: no se encontró '${PYTHON_BIN}'. Instala Python 3.10 o superior." >&2
    exit 1
fi

PYTHON_VERSION="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PYTHON_MAJOR="$("$PYTHON_BIN" -c 'import sys; print(sys.version_info.major)')"
PYTHON_MINOR="$("$PYTHON_BIN" -c 'import sys; print(sys.version_info.minor)')"

if (( PYTHON_MAJOR < 3 || (PYTHON_MAJOR == 3 && PYTHON_MINOR < 10) )); then
    echo "ERROR: se requiere Python 3.10 o superior; se encontró Python ${PYTHON_VERSION}." >&2
    exit 1
fi

"$PYTHON_BIN" -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo
echo "Listo. En VS Code: Cmd/Ctrl+Shift+P > 'Python: Select Interpreter' > venv/bin/python"
echo "Luego prueba: python -m pytest -q"
echo "Luego ejecuta: streamlit run app.py"
