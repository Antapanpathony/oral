#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "══════════════════════════════════════════"
echo " 华语口试练习 · PSLE Chinese Oral Practice"
echo "══════════════════════════════════════════"

# Python check
if ! command -v python3 &>/dev/null; then
  echo "❌  Python 3 is required. Install it and retry."
  exit 1
fi

# Ollama check
if ! command -v ollama &>/dev/null; then
  echo "❌  Ollama not found. Install from https://ollama.com and retry."
  exit 1
fi

# Start Ollama if not already running
if ! curl -sf http://localhost:11434/api/tags &>/dev/null; then
  echo "⏳  Starting Ollama in background…"
  ollama serve &>/dev/null &
  sleep 3
fi

# List available models
MODELS=$(curl -sf http://localhost:11434/api/tags \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print('\n'.join(m['name'] for m in d.get('models',[])))"\
  2>/dev/null || echo "")

if [ -z "$MODELS" ]; then
  echo ""
  echo "⚠️  No Ollama models found."
  echo "   For native audio (no STT needed), pull:"
  echo "     ollama pull gemma4:e4b    (recommended — built-in audio encoder)"
  echo "     ollama pull gemma4:e2b    (smaller, also native audio)"
  echo ""
  read -rp "Pull gemma4:e4b now? (y/n) " ans
  if [[ "$ans" =~ ^[Yy]$ ]]; then
    ollama pull gemma4:e4b
  fi
else
  echo "✅  Available models: $(echo "$MODELS" | tr '\n' ' ')"
fi

# Python venv
if [ ! -d ".venv" ]; then
  echo "⏳  Creating Python virtual environment…"
  python3 -m venv .venv
fi
source .venv/bin/activate

# Install deps quietly
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo ""
echo "🚀  Server starting at http://localhost:8000"
echo "    Open that URL in any modern browser — mic permission required."
echo "    Press Ctrl+C to stop."
echo ""
python3 server.py
