#!/bin/bash
# One-shot setup for STAW-Bench-Shift on Colab (A100). Installs OCR/NLP/Ollama, then starts the
# experiment detached so it survives cell interrupts. Progress: tail -f /content/shift.log
set -x
add-apt-repository -y ppa:alex-p/tesseract-ocr5 >/dev/null 2>&1 || true
apt-get -qq update >/dev/null
apt-get -qq install -y tesseract-ocr tesseract-ocr-tha poppler-utils libfribidi0 libraqm0 zstd >/dev/null
pip -q install pythainlp pdf2image sentence-transformers
(cd /content/code/tjs && npm install --silent tesseract.js@6)
command -v ollama || (curl -fsSL https://ollama.com/install.sh | sh)
export OLLAMA_NUM_PARALLEL=5 OLLAMA_KEEP_ALIVE=24h OLLAMA_MAX_LOADED_MODELS=1
pgrep -x ollama >/dev/null || (setsid nohup ollama serve > /content/ollama.log 2>&1 &)
sleep 8
python -c "from PIL import features; assert features.check('raqm'), 'no raqm'; print('raqm ok')"
cd /content/code && setsid nohup python run_shift.py > /content/shift.log 2>&1 &
sleep 5; tail -3 /content/shift.log; echo STARTED
