"""Loopback-only inference using the locally trained acoustic checkpoint."""
from html import escape
from functools import partial
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
import io
import json
import os
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from pilot import HERE
from source_filter import synthesize
from student import CHECKPOINT, RATE, load_voice, world_waveform

ADDRESS = ("127.0.0.1", int(os.environ.get("VOICE_PLAYGROUND_PORT", "18783")))
ORIGIN = f"http://{ADDRESS[0]}:{ADDRESS[1]}"


@dataclass(frozen=True)
class VoiceOption:
    label: str
    checkpoint: Path
    profiled_waveform: Callable | None = None
    sample_rate: int = RATE
    checkpoint_loader: Callable | None = None
    extra_files: tuple[Path, ...] = ()

    def revision(self):
        profile_time = self.checkpoint.with_name("prosody.json").stat().st_mtime_ns if self.profiled_waveform else None
        return self, self.checkpoint.stat().st_mtime_ns, profile_time, tuple(path.stat().st_mtime_ns for path in self.extra_files)

    def load(self):
        if self.checkpoint_loader is not None:
            return self.checkpoint_loader(self.checkpoint)
        if self.profiled_waveform is not None:
            return load_voice(self.checkpoint, adjusted=True, synthesizer=self.profiled_waveform)
        if self.checkpoint.suffix == ".pt":
            from sequence_voice import restore, speak
            return partial(speak, restore(self.checkpoint))
        return load_voice(self.checkpoint)


def fit_label(checkpoint):
    report=json.loads(checkpoint.with_name("training.json").read_text())
    return f"{report['acoustic_parameters']:,} parameters · {report['phone_examples']:,} sound examples"


def compact_wideband(checkpoint):
    from learn_bandwidth import load_wideband_voice
    return load_wideband_voice(checkpoint)


def versions():
    choices={}
    pooled = CHECKPOINT.parent / "six-4m5-pooled" / CHECKPOINT.name
    if all(p.is_file() for p in (pooled, pooled.with_name("prosody.json"), pooled.with_name("training.json"))):
        choices["six-4m5-prosody"] = VoiceOption("Darian · trained pitch and pauses · WORLD", pooled, world_waveform)
        choices["six-4m5-project"] = VoiceOption("Darian · same model · our waveform generator", pooled, synthesize)
    pauses = CHECKPOINT.parent / "six-4m5-pauses" / CHECKPOINT.name
    if all(p.is_file() for p in (pauses, pauses.with_name("prosody.json"), pauses.with_name("training.json"))):
        choices["six-4m5-pauses-world"] = VoiceOption("Darian · retrained pauses · WORLD", pauses, world_waveform)
        choices["six-4m5-pauses-project"] = VoiceOption("Darian · retrained pauses · our waveform generator", pauses, synthesize)
    phrased = CHECKPOINT.parent / "six-4m5-phrase-shapes" / CHECKPOINT.name
    if all(p.is_file() for p in (phrased, phrased.with_name("prosody.json"), phrased.with_name("training.json"))):
        choices["six-4m5-phrase-shapes-project"] = VoiceOption("Darian · phrase timing and intonation · our waveform generator", phrased, synthesize)
    for version, filename, label in (
        ("darian-context", "context-preview.pt", "Darian · continuous reading · 24 kHz"),
        ("darian-tiny-voca", "preview.pt", "Darian · trained from scratch · 24 kHz"),
        ("darian-speaker-decoder", "speaker-preview.pt", "Darian · speaker-matched decoder · 24 kHz"),
    ):
        preview = CHECKPOINT.parent / "darian-tiny-voca" / filename
        if preview.is_file():
            from darian_voca import playground_voice
            choices[version] = VoiceOption(label, preview, sample_rate=24000, checkpoint_loader=playground_voice)
    compact = CHECKPOINT.parent / "contrastive-phone" / CHECKPOINT.name
    decoder = CHECKPOINT.parent / "contrastive-bandwidth" / "decoder.pt"
    profile = compact.with_name("prosody.json")
    g2p = CHECKPOINT.parent / "tiny-voca-assets" / "phonemizer"
    if all(p.is_file() for p in (compact, profile, decoder, g2p/"g2p.npz", g2p/"g2p.json")):
        choices["darian-compact-wideband"] = VoiceOption("Darian · compact wideband · 24 kHz",
                compact, sample_rate=24000, checkpoint_loader=compact_wideband, extra_files=(profile, decoder))
    for key,label in (("sequence-periodicity","Own synthesizer · learned voicing mix"),
                      ("sequence-full","Own synthesizer · full-reading training"),
                      ("sequence-wave","Own synthesizer · excerpt training")):
        sequence=CHECKPOINT.parent/key/"reader.pt"
        if sequence.is_file() and sequence.with_name("training.json").is_file():
            choices[key]=VoiceOption(label,sequence)
    for key in ("six-4m5-pooled","six-4m5"):
        six=CHECKPOINT.parent/key/CHECKPOINT.name
        if six.is_file() and six.with_name("training.json").is_file():
            choices[key]=VoiceOption(fit_label(six),six)
    choices["latest"]=VoiceOption(fit_label(CHECKPOINT),CHECKPOINT)
    expanded=CHECKPOINT.parent/"expanded-300k"/CHECKPOINT.name
    if expanded.is_file() and expanded.with_name("training.json").is_file():
        choices["expanded-300k"]=VoiceOption(fit_label(expanded),expanded)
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
                choices[f"{directory.name}/{name}"]=VoiceOption(f"{label} · {report['phone_examples']:,} sound examples",path)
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
        url = urlsplit(self.path)
        if url.path == "/" and self.headers.get("Host") == ORIGIN[7:]:
            selected = parse_qs(url.query).get("version", [None])[0]
            options="".join(f'<option value="{escape(k)}"{" selected" if k == selected else ""}>{escape(v.label)}</option>'
                            for k,v in versions().items())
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
            choice=choices[selected]
            if not 1 <= len(text) <= 3000:
                raise ValueError("Enter 1 to 3,000 characters.")
            with self.server.inference_lock:
                # Atomic checkpoint replacement lets later fits go live between requests.
                version = choice.revision()
                if self.server.version != version:
                    self.server.speak = choice.load()
                    self.server.version = version
                audio = self.server.speak(text)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return self.reply(400,str(exc).encode(),"text/plain")
        buf=io.BytesIO()
        with wave.open(buf,"wb") as wav:
            wav.setparams((1,2,choice.sample_rate,0,"NONE",""))
            wav.writeframes(audio.tobytes())
        self.reply(200,buf.getvalue(),"audio/wav")


if __name__ == "__main__":
    with ThreadingHTTPServer(ADDRESS,Playground) as server:
        server.version=None
        server.inference_lock=threading.Lock()
        print(ORIGIN,flush=True)
        server.serve_forever()
