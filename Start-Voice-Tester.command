#!/bin/zsh
cd -- "${0:A:h}" || exit 1
if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:18770/ | grep -q 'Emotion interpreter'; then
  open http://127.0.0.1:18770/
  exit 0
fi
(
  for attempt in {1..45}; do
    if curl --noproxy '*' -fsS --max-time 1 http://127.0.0.1:18770/ 2>/dev/null | grep -q 'Emotion interpreter'; then
      open http://127.0.0.1:18770/
      break
    fi
    sleep 1
  done
) &
exec /usr/bin/python3 -u serve.py
