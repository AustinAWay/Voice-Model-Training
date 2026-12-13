#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root="${VOICE_MODEL_ROOT:-$HOME/Documents/Codex/2026-12-03/new-chat-3/voice-interpreter}"
base="$root/outputs/expressive-voice"
runtime="$base/runtime/sandbox"
if [ ! -x "$runtime/venv/bin/python" ]; then
  echo "Missing the Darian runtime at $runtime. Set VOICE_MODEL_ROOT to the original voice-interpreter checkout."
  exit 1
fi
export PYTHONPATH="$runtime/vendor/tiny-voca/src:$runtime/vendor/dizione/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec "$runtime/venv/bin/python" -u train_project.py "$base/student" "$@"
