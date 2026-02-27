#!/bin/sh
cd `dirname $0`

# Create a virtual environment to run our code
VENV_NAME="venv"
PYTHON="$VENV_NAME/bin/python"

if ! $PYTHON -m pip install packaging pyinstaller -Uqq; then
    exit 1
fi

$PYTHON -m PyInstaller --onefile --hidden-import="googleapiclient" --collect-all mediapipe \
    --add-data "src/models/gesture_recognizer.task:." \
    src/main.py
tar -czvf dist/archive.tar.gz meta.json ./dist/main
