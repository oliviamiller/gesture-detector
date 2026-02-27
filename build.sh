#!/bin/sh
cd `dirname $0`

# Create a virtual environment to run our code
VENV_NAME="venv"
PYTHON="$VENV_NAME/bin/python"

if ! $PYTHON -m pip install packaging pyinstaller -Uqq; then
    exit 1
fi

# Download the MediaPipe gesture recognizer model if not already present
MODEL_PATH="src/models/gesture_recognizer.task"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"
if [ ! -f "$MODEL_PATH" ]; then
    echo "Downloading gesture_recognizer.task..."
    curl -fsSL -o "$MODEL_PATH" "$MODEL_URL" || { echo "Failed to download model" >&2; exit 1; }
fi

$PYTHON -m PyInstaller --onefile --hidden-import="googleapiclient" --collect-all mediapipe \
    --add-data "src/models/gesture_recognizer.task:." \
    src/main.py
tar -czvf dist/archive.tar.gz meta.json ./dist/main
