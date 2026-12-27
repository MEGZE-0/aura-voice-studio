#!/usr/bin/env bash
set -euo pipefail

cd /home/meg/speech-models

# Start Python voice/emotion/Ollama/TTS bridge in background if not already running
if ! curl -sf http://127.0.0.1:8787/health >/dev/null 2>&1; then
  ./.venv/bin/python server.py >/tmp/signalorb_server.log 2>&1 &
  SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  sleep 2
fi

cd /run/media/meg/WORK/signal-orb-desktop
npx electron .
