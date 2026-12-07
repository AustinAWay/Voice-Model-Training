#!/bin/zsh
set -eu
VOICE_MODEL_ROOT=${VOICE_MODEL_ROOT:-/Users/austinway/Documents/Codex/2026-12-03/new-chat-3/voice-interpreter}
VOICE_RUNTIME="$VOICE_MODEL_ROOT/outputs/expressive-voice/runtime/sandbox"
export PYTHONPATH="$VOICE_RUNTIME/app:$VOICE_RUNTIME/vendor/tiny-voca/src:$VOICE_RUNTIME/vendor/dizione/src"
VOICE_SANDBOX_PORT=${VOICE_SANDBOX_PORT:-18790}
if "$VOICE_RUNTIME/venv/bin/python" - "$VOICE_SANDBOX_PORT" <<'PY'
import json, sys, urllib.request
try:
    with urllib.request.urlopen('http://127.0.0.1:'+sys.argv[1]+'/setup', timeout=1) as response:
        setup = json.load(response)
    sys.exit(0 if setup.get('total_learned_values') == 5701469 and setup.get('default_decoder') == '10' else 1)
except (OSError, ValueError):
    sys.exit(1)
PY
then
    print "Darian sandbox is already running at http://127.0.0.1:$VOICE_SANDBOX_PORT/"
    exit 0
fi
exec "$VOICE_RUNTIME/venv/bin/python" "$VOICE_RUNTIME/app/darian_sandbox.py" --root "$VOICE_MODEL_ROOT" --out "$VOICE_MODEL_ROOT/outputs/expressive-voice/sandbox" --port "$VOICE_SANDBOX_PORT"
