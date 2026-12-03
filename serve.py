"""Run the two saved interpreters on http://localhost:18771."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from interpreter import ROOT, STYLE, LEVEL, load, infer, encode, tokens

import joblib
from local_v2 import OUT as LOCAL_OUT, boundary, predict as predict_local
def interpret(text):
    if not (ROOT / "models/goemotions/model_quantized.onnx").exists():
        raise ValueError("Download the optional pretrained checkpoint using the command in README.md.")
    from emotion_reader import interpret as run_reader
    return run_reader(text)
from passage_v3 import Predictor, OUT as V3_OUT

# Publish only checkpoints from a completed training run.
from threading import Lock
from functools import lru_cache
from dialogue_v5 import predict as predict_dialogue
from dialogue_v5_data import OUT as DIALOGUE_OUT, AUDIT as DIALOGUE_AUDIT

@lru_cache(maxsize=1)
def current_dialogue():
    decision=json.loads((DIALOGUE_AUDIT/"training.json").read_text())["selected"]
    name="context" if decision["context"] else "isolated"
    return joblib.load(DIALOGUE_OUT/(name+".joblib"))

model_lock = Lock()
cached_v3 = None
cached_digest = None

def current_v3():
    global cached_v3, cached_digest
    with model_lock:
        report = json.loads((V3_OUT / "training.json").read_text())
        if report["sha256"] != cached_digest:
            import hashlib
            digest = hashlib.sha256((V3_OUT / "reader.pt").read_bytes()).hexdigest()
            if digest == report["sha256"]:
                cached_v3 = Predictor()
                cached_digest = digest
        return cached_v3, cached_digest

from segment_reader import interpret as interpret_segments
from reader_v4 import OUT as V4_OUT, predict as predict_v4, predict_stance
selection = json.loads((V4_OUT / "selection.json").read_text())
V4_MODEL = joblib.load(V4_OUT / selection["checkpoint"])

STANCE = joblib.load(V4_OUT / "stance-transfer.joblib")
LOCAL_MODEL = joblib.load(LOCAL_OUT / "reader.joblib")
from timeline import timeline
from blends import load_blend

from expanded import load_expanded
from improve import load_new

TAGGERS = {
    version: {name: loader(name) for name in ("jev-like", "bigru")}
    for version, loader in [
        ("performance", lambda name: load_new(name, emotion_only=True)),
        ("expanded", load_expanded),
        ("original", load_blend),
    ]
}
MODELS = {name: load(name) for name in ("jev-like", "bigru")}


class Handler(BaseHTTPRequestHandler):
    timeout = 20

    def reply(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/dialogue":
            return self.reply(200,(ROOT/"dialogue-v5.html").read_bytes(),"text/html; charset=utf-8")
        if self.path == "/dialogue-results":
            return self.reply(200,(DIALOGUE_AUDIT/"results.json").read_bytes(),"application/json")
        if self.path == "/dialogue-predictions":
            return self.reply(200,(DIALOGUE_AUDIT/"predictions.jsonl").read_bytes(),"application/x-ndjson")
        if self.path == "/benchmark":
            return self.reply(200,(ROOT/"benchmark-v4.html").read_bytes(),"text/html; charset=utf-8")
        if self.path == "/held-out-comments":
            return self.reply(200,(ROOT/"evaluation/v4/comment-predictions.jsonl").read_bytes(),"application/x-ndjson")
        if self.path == "/stance-results":
            return self.reply(200,(V4_OUT/"literary-evaluation.json").read_bytes(),"application/json")
        if self.path == "/benchmark-results":
            return self.reply(200,(V4_OUT/"evaluation.json").read_bytes(),"application/json")
        if self.path == "/":
            self.reply(
                200, (ROOT / "compare.html").read_bytes(), "text/html; charset=utf-8"
            )
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/predict":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2_000_000:
                return self.send_error(413)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError
            if "text" in data:
                passage = data["text"]
                if not isinstance(passage, str) or not passage.strip():
                    raise ValueError
                version = data.get("version", "passage-v3")
                use_context = version == "local-v2" and boundary.search(passage.strip())
                data = dict(line=passage, before=passage if use_context else "", after="")
            else:
                version = data.get("version", "performance")
                if any(not isinstance(data.get(k), str) for k in ("before", "line", "after")):
                    raise ValueError
            if version == "segments":
                result=interpret_segments(V4_MODEL,STANCE,data["line"])
                return self.reply(200,json.dumps({"segments":result}).encode(),"application/json")
            if version == "dialogue-v5":
                turns=[t.strip() for t in data["line"].splitlines() if t.strip()]
                return self.reply(200,json.dumps({"turns":predict_dialogue(current_dialogue(),turns)}).encode(),"application/json")
            if version == "passage-v4-stance" and data["line"].strip():
                return self.reply(200,json.dumps({"spans":predict_stance(V4_MODEL,STANCE,data["line"])}).encode(),"application/json")
            if version == "passage-v4" and data["line"].strip():
                return self.reply(200,json.dumps({"spans":predict_v4(V4_MODEL,data["line"])}).encode(),"application/json")
            if version == "compare-local" and data["line"].strip():
                model, digest = current_v3()
                if model is None:
                    return self.reply(503, b'{"error":"Checkpoint unavailable."}', "application/json")
                text = data["line"]
                previous = predict_local(LOCAL_MODEL, text, text if boundary.search(text.strip()) else "", include_scores=True)
                comparison = {
                    "revised": {"spans":predict_stance(V4_MODEL,STANCE,text), "cuts":{**V4_MODEL["cuts"], "dislike":STANCE["cut"]}, "neutral_weight":0},
                    "v4": {"spans":predict_v4(V4_MODEL,text), "cuts":V4_MODEL["cuts"], "neutral_weight":0},
                    "v2": {"spans":previous, "cuts":dict.fromkeys(LOCAL_MODEL[3],LOCAL_MODEL[4]), "neutral_weight":1},
                    "v3": {"spans":model.predict(text,include_scores=True), "cuts":model.cuts, "neutral_weight":model.neutral_weight},
                }
                metrics = json.loads((V4_OUT / "evaluation.json").read_text())
                return self.reply(200,json.dumps({"comparison":comparison,"metrics":metrics}).encode(),"application/json")
            if version == "passage-v3" and data["line"].strip():
                model, digest = current_v3()
                if model is None:
                    return self.reply(503, b'{"error":"Training checkpoint unavailable."}', "application/json")
                result = {"model":"passage-v3","checkpoint_sha256":digest,"spans":model.predict(data["line"], include_scores=True)}
                return self.reply(200, json.dumps(result).encode(), "application/json")
            if version in ("reader", "local-v2") and data["line"].strip():
                try:
                    spans = (predict_local(LOCAL_MODEL, data["line"], data["before"], data["after"])
                             if version == "local-v2" else interpret(data["line"]))
                except ValueError as exc:
                    return self.reply(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                return self.reply(200, json.dumps({"spans": spans}).encode(), "application/json")
            if version not in TAGGERS or not tokens(data["line"]):
                raise ValueError
        except (ValueError, UnicodeError):
            return self.reply(
                400,
                b'{"error":"Enter a spoken line with English words or punctuation."}',
                "application/json",
            )
        row = dict(
            line=data["line"],
            before=[data["before"]],
            after=[data["after"]],
            style=STYLE[0],
        )
        result = {}
        for name, (model, vocab) in MODELS.items():
            x, _, _ = encode([row], vocab)
            s, l = infer(model, x)
            result[name] = dict(
                style=dict(zip(STYLE, s[0].tolist())),
                intensity=dict(zip(LEVEL, l[0].tolist())),
            )
        clipped = any(
            len(tokens(data[k])) > limit
            for k, limit in (("before", 48), ("line", 64), ("after", 48))
        )
        self.reply(
            200,
            json.dumps(
                dict(
                    models=result,
                    clipped=clipped,
                    version=version,
                    words=timeline(data, TAGGERS[version]),
                )
            ).encode(),
            "application/json",
        )


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 18771), Handler) as server:
        print("Listening on http://localhost:18771", flush=True)
        server.serve_forever()
