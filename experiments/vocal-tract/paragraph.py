"""Render the locked text-only controllers on one complete paragraph."""

import argparse
import hashlib
import statistics
from time import perf_counter, process_time

from pilot import (
    Decoder,
    Path,
    Synth,
    features,
    joblib,
    json,
    length,
    np,
    transcript,
    words,
    write,
)


def score_audio(stats, text, out, whisper):
    from faster_whisper import WhisperModel
    from rapidfuzz.distance import Levenshtein
    from scipy.signal import resample_poly
    from scipy.io import wavfile

    judge = WhisperModel(str(whisper), device="cpu", compute_type="int8", cpu_threads=2)
    for arm in stats:
        rate, raw = wavfile.read(out / f"paragraph-{arm}.wav")
        samples = resample_poly(raw.astype(np.float32) / 32768, 16000, rate)
        segments, _ = judge.transcribe(
            samples,
            language="en",
            beam_size=1,
            temperature=0,
            condition_on_previous_text=False,
        )
        ref = words(text)
        hyp = words(" ".join(segment.text for segment in segments))
        stats[arm].update(words=len(ref), errors=Levenshtein.distance(ref, hyp))


def render_paragraph(records, library, speaker, out, whisper=None):
    manifest = json.loads((out / "split.json").read_text())
    locked = json.loads((out / "locked.json").read_text())
    ck = out / "controller.joblib"
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == locked["model_sha256"]
    model = joblib.load(ck)
    synth = Synth(library, speaker)
    decoder = Decoder()
    text = " ".join(transcript(records / (i + ".wav")) for i in manifest["paragraph"])
    phones = [ph for word in words(text) for ph in decoder.lookup_word(word).split()]
    stats = {}
    for arm in ("baseline", "feedback"):
        dest = out / f"paragraph-{arm}.wav"
        wall, cpu = [], []
        for _ in range(3):
            start, clock = perf_counter(), process_time()
            ds, fs = np.exp(model.predict(features(phones))).T
            synth.render(
                dest,
                phones,
                np.clip(ds * locked[arm + "_scale"], 0.025, 0.32),
                np.clip(fs, 65, 400),
            )
            wall.append(perf_counter() - start)
            cpu.append(process_time() - clock)
        seconds = length(dest)
        stats[arm] = dict(
            audio_seconds=seconds,
            wall_seconds=wall,
            cpu_seconds=cpu,
            wall_per_ten_seconds=statistics.median(wall) * 10 / seconds,
        )
    if whisper:
        score_audio(stats, text, out, whisper)
    write(out / "paragraph.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("records", "library", "speaker", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--whisper", type=Path)
    render_paragraph(**vars(parser.parse_args()))
