"""Loopback-only inference using the locally trained acoustic checkpoint."""
from html import escape
import io
import json
import os
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
from pilot import HERE, fingerprint
from student import CHECKPOINT, RATE, render

ADDRESS = ("127.0.0.1", int(os.environ.get("VOICE_PLAYGROUND_PORT", "18783")))
ORIGIN = f"http://{ADDRESS[0]}:{ADDRESS[1]}"


def fit_label(checkpoint):
    report=json.loads(checkpoint.with_name("training.json").read_text())
    return f"{report['acoustic_parameters']:,} parameters · {report['phone_examples']:,} sound examples"


def versions():
    choices={}
    pooled = CHECKPOINT.parent / "six-4m5-pooled" / CHECKPOINT.name
    if all(p.is_file() for p in (pooled, pooled.with_name("prosody.json"), pooled.with_name("training.json"))):
        choices["six-4m5-prosody"] = ("Darian · trained pitch and pauses · WORLD", pooled)
    for key,label in (("sequence-periodicity","Own synthesizer · learned voicing mix"),
                      ("sequence-full","Own synthesizer · full-reading training"),
                      ("sequence-wave","Own synthesizer · excerpt training")):
        sequence=CHECKPOINT.parent/key/"reader.pt"
        if sequence.is_file() and sequence.with_name("training.json").is_file():
            choices[key]=(label,sequence)
    for key in ("six-4m5-pooled","six-4m5"):
        six=CHECKPOINT.parent/key/CHECKPOINT.name
        if six.is_file() and six.with_name("training.json").is_file():
            choices[key]=(fit_label(six),six)
    choices["latest"]=(fit_label(CHECKPOINT),CHECKPOINT)
    expanded=CHECKPOINT.parent/"expanded-300k"/CHECKPOINT.name
    if expanded.is_file() and expanded.with_name("training.json").is_file():
        choices["expanded-300k"]=(fit_label(expanded),expanded)
    for directory in sorted(CHECKPOINT.parent.glob("continuation-*")):
        comparison=directory/"comparison.json"
        if not comparison.is_file():continue
        report=json.loads(comparison.read_text())
        for trial in report["trials"]:
            passes=trial["extra_passes"]
            name="base" if passes==0 else f"plus-{passes}"
            path=directory/(name+".joblib")
            if path.is_file():
                label="Original fit" if passes==0 else f"+{passes} training passes"
                choices[f"{directory.name}/{name}"]=(f"{label} · {report['phone_examples']:,} sound examples",path)
    return choices


class Playground(BaseHTTPRequestHandler):
    timeout = 15

    def reply(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/" and self.headers.get("Host") == ORIGIN[7:]:
            options="".join(f'<option value="{escape(k)}">{escape(label)}</option>' for k,(label,_) in versions().items())
            page=(HERE/"playground.html").read_text().replace("MODEL_OPTIONS",options)
            self.reply(200, page.encode(), "text/html; charset=utf-8")
        elif self.path == "/compare" and self.headers.get("Host") == ORIGIN[7:] and (CHECKPOINT.parent/"resynthesis.html").is_file():
            self.reply(200,(CHECKPOINT.parent/"resynthesis.html").read_bytes(),"text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        if (self.path != "/generate" or self.headers.get("Origin") != ORIGIN
                or self.headers.get("Host") != ORIGIN[7:] or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 64000:
                raise ValueError("Invalid request length.")
            data=json.loads(self.rfile.read(size))
            text=data["text"].strip()
            choices = versions()
            selected = data.get("version", next(iter(choices)))
            _,checkpoint=choices[selected]
            profile_path = checkpoint.with_name("prosody.json") if selected == "six-4m5-prosody" else None
            if not 1 <= len(text) <= 3000:
                raise ValueError("Enter 1 to 3,000 characters.")
            with self.server.inference_lock:
                # Atomic checkpoint replacement lets later fits go live between requests.
                version = (checkpoint,checkpoint.stat().st_mtime_ns,
                           profile_path.stat().st_mtime_ns if profile_path else None)
                if self.server.version != version:
                    profile = None
                    if profile_path:
                        saved = json.loads(profile_path.read_text())
                        if saved["checkpoint"] != fingerprint(checkpoint):
                            raise ValueError("The pitch and pause settings belong to a different checkpoint.")
                        profile = saved["profiles"]
                    if checkpoint.suffix == ".pt":
                        from sequence_voice import restore
                        self.server.model = restore(checkpoint)
                    else:
                        self.server.model = joblib.load(checkpoint)
                    self.server.prosody = profile
                    self.server.version = version
                if checkpoint.suffix == ".pt":
                    from sequence_voice import speak
                    audio=speak(self.server.model,text)
                else:
                    audio = render(text, self.server.model, conditional_pitch=self.server.prosody is not None,
                                   prosody=self.server.prosody)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return self.reply(400,str(exc).encode(),"text/plain")
        buf=io.BytesIO()
        with wave.open(buf,"wb") as wav:
            wav.setparams((1,2,RATE,0,"NONE",""))
            wav.writeframes(audio.tobytes())
        self.reply(200,buf.getvalue(),"audio/wav")


if __name__ == "__main__":
    with ThreadingHTTPServer(ADDRESS,Playground) as server:
        server.version=None
        server.inference_lock=threading.Lock()
        print(ORIGIN,flush=True)
        server.serve_forever()
