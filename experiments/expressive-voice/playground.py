"""Serve an interactive Eleven v4 playground on loopback."""
import getpass
import io
import json
import os
import sqlite3
import urllib.error
import uuid
import wave
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer

from pilot import CAP, HERE, OUTPUT, charge, synthesis

LIVE = OUTPUT / "live"
ADDRESS = ("127.0.0.1", 18783)
ORIGIN = "http://127.0.0.1:18783"


class Playground(BaseHTTPRequestHandler):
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
                raise ValueError()
            data = json.loads(self.rfile.read(size))
            text = data["text"].strip()
            rid = str(uuid.UUID(data["id"]))
            if not 1 <= len(text) <= 3000:
                raise ValueError()
        except (ValueError, TypeError, KeyError, AttributeError):
            return self.reply(400,b"Enter 1 to 3,000 characters.","text/plain")
        db = self.server.ledger
        cost = charge(text, self.server.rate)
        with db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT audio FROM playground WHERE id=?", (rid,)).fetchone()
            if previous:
                if previous[0]:
                    return self.reply(200,previous[0],"audio/wav")
                return self.reply(409,b"The earlier request has no saved audio. Check usage before trying again.","text/plain")
            paid = db.execute("SELECT SUM(reserved) FROM clips").fetchone()[0]
            extra = db.execute("SELECT COALESCE(SUM(reserved),0) FROM playground").fetchone()[0]
            if paid + extra + cost > CAP:
                return self.reply(402,b"The $10 estimated pilot limit has been reached.","text/plain")
            db.execute("INSERT INTO playground(id,reserved) VALUES (?,?)",(rid,cost))
        try:
            pcm,request,credits = synthesis(self.server.voice,text,self.server.key)
            if not pcm or len(pcm)%2:
                raise ValueError()
            buf=io.BytesIO()
            with wave.open(buf,"wb") as wav:
                wav.setparams((1,2,24000,0,"NONE",""))
                wav.writeframes(pcm)
            audio=buf.getvalue()
            with db:
                db.execute("UPDATE playground SET audio=?,request=?,credits=? WHERE id=?",(audio,request,credits,rid))
        except urllib.error.HTTPError as e:
            return self.reply(502,f"ElevenLabs returned HTTP {e.code}. No automatic retry.".encode(),"text/plain")
        except (OSError,ValueError):
            return self.reply(502,b"Audio could not be retrieved. No automatic retry.","text/plain")
        self.reply(200,audio,"audio/wav")


if __name__ == "__main__":
    cfg=json.loads((LIVE/"manifest.json").read_text())
    with HTTPServer(ADDRESS,Playground) as server:
        server.voice=cfg["voice"]
        server.rate=Decimal(cfg["usd_per_1000"])
        server.ledger=sqlite3.connect(LIVE/"ledger.sqlite")
        server.ledger.execute("CREATE TABLE IF NOT EXISTS playground(id TEXT PRIMARY KEY,reserved INTEGER NOT NULL,audio BLOB,request TEXT,credits TEXT)")
        server.key=os.environ.get("ELEVENLABS_API_KEY") or getpass.getpass("ElevenLabs credential: ")
        print(ORIGIN,flush=True)
        server.serve_forever()
