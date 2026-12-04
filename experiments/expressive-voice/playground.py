"""Loopback-only inference using the locally trained acoustic checkpoint."""
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
from pilot import HERE
from student import CHECKPOINT, RATE, render

ADDRESS = ("127.0.0.1", 18783)
ORIGIN = "http://127.0.0.1:18783"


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
            self.reply(200, (HERE/"playground.html").read_bytes(), "text/html; charset=utf-8")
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
            text = json.loads(self.rfile.read(size))["text"].strip()
            if not 1 <= len(text) <= 3000:
                raise ValueError("Enter 1 to 3,000 characters.")
            with self.server.inference_lock:
                # Atomic checkpoint replacement lets later fits go live between requests.
                version = CHECKPOINT.stat().st_mtime_ns
                if self.server.version != version:
                    self.server.model = joblib.load(CHECKPOINT)
                    self.server.version = version
                audio = render(text, self.server.model)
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
