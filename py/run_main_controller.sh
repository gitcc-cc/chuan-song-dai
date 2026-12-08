#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -n "${MAIN_CONTROLLER_PYTHON:-}" ]; then
    PYTHON_BIN="$MAIN_CONTROLLER_PYTHON"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
elif /usr/bin/python3 -c "import paho.mqtt.client" >/dev/null 2>&1; then
    PYTHON_BIN="/usr/bin/python3"
elif [ -x "/home/sunrise/miniforge3/envs/prod/bin/python" ]; then
    PYTHON_BIN="/home/sunrise/miniforge3/envs/prod/bin/python"
else
    PYTHON_BIN="python3"
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/main_controller.py" "$@"
