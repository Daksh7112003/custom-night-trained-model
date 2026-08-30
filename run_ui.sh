#!/usr/bin/env bash
# Launch Thermal Vision AI Native PyQt6 Desktop Application
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
VENV_PYTHON="/home/daksh/yolo11-detection/venv/bin/python3"

echo "============================================================"
echo "  🛸 Launching Thermal Vision AI Desktop UI (PyQt6)"
echo "============================================================"

# Try launching PyQt6 desktop application first
if $VENV_PYTHON -c "import PyQt6" 2>/dev/null; then
    echo "[INFO] Launching PyQt6 Native Desktop GUI Application..."
    $VENV_PYTHON "$SCRIPT_DIR/pyqt_app.py"
else
    echo "[INFO] Launching Web UI Dashboard at http://127.0.0.1:5000"
    $VENV_PYTHON "$SCRIPT_DIR/web_app.py"
fi
