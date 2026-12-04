"""Single-reader LibriTTS pilot. Run with records, VTL dylib, speaker file, output directory."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import xml.etree.ElementTree as ET

import joblib
import numpy as np
import parselmouth
from pocketsphinx import Decoder
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def words(text):
    return re.findall("[a-z]+(?:'[a-z]+)?", text.lower())


def transcript(path):
    return path.with_suffix(".normalized.txt").read_text().strip()


def length(path):
    rate, audio = wavfile.read(path)
    return len(audio) / rate


def reserve(records, out):
    files = sorted(records.glob("6313_*.wav"))
    pool = [p for p in files if p.name.split("_")[1] != "66125"]
    held = [p for p in files if p.name.split("_")[1] == "66125" and 1 < length(p) <= 7]
    test = held[:6]
    train = []
    seconds = 0
    for p in pool:
        duration = length(p)
        if seconds + duration <= 900:
            train.append(p)
            seconds += duration
    assert 890 < seconds <= 900 and len(test) == 6
    # Consecutive utterances from the same source paragraph.
    groups = {}
    for p in files:
        if p.name.split("_")[1] == "66125":
            groups.setdefault(p.stem.rsplit("_", 1)[0], []).append(p)
    paragraph = next(
        g
        for g in groups.values()
        if len(g) >= 2 and not set(test).intersection(g) and sum(map(length, g)) < 25
    )
    manifest = dict(
        train=[p.stem for p in train],
        train_seconds=seconds,
        test=[p.stem for p in test],
        paragraph=[p.stem for p in paragraph],
    )
    dest = out / "split.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == manifest
    else:
        write(dest, manifest)
    return train, test, paragraph


def alignment(path, dec):
    rate, raw = wavfile.read(path)
    audio = (
        resample_poly(raw.astype(float), 16000, rate)
        .clip(-32768, 32767)
        .astype("<i2")
        .tobytes()
    )
    tokens = words(transcript(path))
    dec.set_align_text(" ".join(tokens))

    def process():
        dec.start_utt()
        dec.process_raw(audio, False, True)
        dec.end_utt()

    process()
    dec.set_alignment()
    process()
    pitch = parselmouth.Sound(raw.astype(float) / 32768, rate).to_pitch(
        time_step=0.01, pitch_floor=65, pitch_ceiling=450
    )
    f = pitch.selected_array["frequency"]
    voiced = f > 0
    if not voiced.any():
        raise ValueError("No voiced frames")
    contour = np.interp(pitch.xs(), pitch.xs()[voiced], f[voiced])
    phones, durations, heights = [], [], []
    for word in dec.get_alignment():
        if word.name.startswith("<") and word.duration > 0:
            phones.append("SIL")
            durations.append(word.duration / 100)
            heights.append(float(np.median(contour)))
            continue
        for phone in word:
            if phone.duration <= 0:
                continue
            mid = (phone.start + phone.duration / 2) / 100
            phones.append(phone.name)
            durations.append(phone.duration / 100)
            heights.append(np.interp(mid, pitch.xs(), contour))
    if not phones:
        raise ValueError("Empty alignment")
    return phones, durations, heights


def features(phones):
    return [
        dict(
            phone=p,
            previous=phones[i - 1] if i else "^",
            following=phones[i + 1] if i + 1 < len(phones) else "$",
            position=i / max(1, len(phones) - 1),
        )
        for i, p in enumerate(phones)
    ]


arpa = "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
sampa = "a: E @ O aU aI b tS d D E 6 e: f g h I i: dZ k l m n N o: OY p r s S t T U u: v u j z Z".split()
mapping = dict(zip(arpa, sampa), SIL="")


class Synth:
    def __init__(self, library, speaker):
        self.lib = ctypes.CDLL(str(library.resolve()))
        assert self.lib.vtlInitialize(os.fsencode(speaker)) == 0

    def render(self, path, phones, durations, heights):
        with tempfile.TemporaryDirectory() as folder:
            seg, ges = [Path(folder) / name for name in ("line.seg", "line.ges")]
            seg.write_text(
                "".join(
                    f"name = {mapping[p]}; duration_s = {d:.6f};\n"
                    for p, d in zip(phones, durations)
                )
            )
            assert (
                self.lib.vtlSegmentSequenceToGesturalScore(
                    os.fsencode(seg), os.fsencode(ges), False
                )
                == 0
            )
            score = ET.parse(ges)
            seq = score.find(".//gesture_sequence[@type='f0-gestures']")
            for child in list(seq):
                seq.remove(child)
            for d, f in zip(durations, heights):
                ET.SubElement(
                    seq,
                    "gesture",
                    value=str(12 * np.log2(f)),
                    duration_s=str(d),
                    slope="0",
                    time_constant_s="0.025",
                    neutral="0",
                )
            score.write(ges)
            n = ctypes.c_int()
            assert (
                self.lib.vtlGesturalScoreToAudio(
                    os.fsencode(ges), os.fsencode(path), None, ctypes.byref(n), False
                )
                == 0
            )


def main(records, library, speaker, out, whisper):
    from faster_whisper import WhisperModel
    from rapidfuzz.distance import Levenshtein

    out.mkdir(parents=True, exist_ok=True)
    train, test, paragraph = reserve(records, out)
    synth = Synth(library, speaker)
    decoder = Decoder(loglevel="FATAL")
    import cmudict
    from rapidfuzz.process import extractOne

    lexicon = cmudict.dict()

    def ensure_words(path):
        for word in words(transcript(path)):
            if not decoder.lookup_word(word):
                nearest = extractOne(
                    word, lexicon.keys(), scorer=Levenshtein.normalized_similarity
                )[0]
                decoder.add_word(
                    word, " ".join(re.sub("[0-9]", "", p) for p in lexicon[nearest][0])
                )

    def pronunciation(path):
        ensure_words(path)
        return [
            p for w in words(transcript(path)) for p in decoder.lookup_word(w).split()
        ]

    xs, ys, used, skipped = [], [], [], {}
    for path in train:
        try:
            ensure_words(path)
            phones, ds, fs = alignment(path, decoder)
            if set(phones) - mapping.keys():
                raise ValueError("Unknown phone")
        except (RuntimeError, ValueError) as err:
            skipped[path.stem] = str(err)
            continue
        xs.extend(features(phones))
        ys.extend(np.log(np.column_stack([ds, fs])))
        used.append(path)
    assert used and xs
    model = make_pipeline(DictVectorizer(), Ridge(alpha=2.0, solver="lsqr")).fit(xs, ys)
    joblib.dump(model, out / "controller.joblib")
    teacher = WhisperModel(
        str(whisper), device="cpu", compute_type="int8", cpu_threads=2
    )

    def recognize(wav):
        rate, audio = wavfile.read(wav)
        samples = resample_poly(audio.astype(np.float32) / 32768, 16000, rate)
        segments, _ = teacher.transcribe(
            samples,
            language="en",
            beam_size=1,
            temperature=0,
            condition_on_previous_text=False,
        )
        return words(" ".join(s.text for s in segments))

    def render(path, scale, dest):
        ps = pronunciation(path)
        ds, fs = np.exp(model.predict(features(ps))).T
        synth.render(dest, ps, np.clip(scale * ds, 0.025, 0.32), np.clip(fs, 65, 400))

    # Both arms render and decode the same candidates on training utterances.
    # Only the feedback arm may update its global duration scalar using ASR.
    tune = [p for p in used if 2 < length(p) < 6][:4]
    assert len(tune) == 4
    losses = {}
    for scale in (1.0, 0.8, 1.25):
        errors = 0
        for p in tune:
            render(p, scale, out / "search.wav")
            errors += Levenshtein.distance(
                words(transcript(p)), recognize(out / "search.wav")
            )
        losses[scale] = errors
    (out / "search.wav").unlink()
    best = min(losses, key=losses.get)
    write(
        out / "locked.json",
        dict(
            model_sha256=hashlib.sha256(
                (out / "controller.joblib").read_bytes()
            ).hexdigest(),
            baseline_scale=1.0,
            feedback_scale=best,
            training_word_errors=losses,
        ),
    )
    copy_failures = {}
    trials = []
    for p in test + paragraph:
        ensure_words(p)
        for arm, scale in [
            ("reference", None),
            ("copy", None),
            ("baseline", 1.0),
            ("feedback", best),
        ]:
            dest = out / f"{p.stem}-{arm}.wav"
            started = time.perf_counter()
            if arm == "reference":
                dest.write_bytes(p.read_bytes())
            elif arm == "copy":
                try:
                    synth.render(dest, *alignment(p, decoder))
                except (ValueError, RuntimeError) as exc:
                    copy_failures[p.stem] = str(exc)
                    continue
            else:
                render(p, scale, dest)
            elapsed = time.perf_counter() - started
            hyp = recognize(dest)
            ref = words(transcript(p))
            trials.append(
                dict(
                    id=p.stem,
                    arm=arm,
                    paragraph=p in paragraph,
                    words=len(ref),
                    errors=Levenshtein.distance(ref, hyp),
                    seconds=length(dest),
                    wall_seconds=elapsed,
                )
            )
    write(
        out / "results.json",
        dict(
            used_seconds=sum(map(length, used)),
            aligned=len(used),
            skipped=skipped,
            copy_failures=copy_failures,
            phones=len(xs),
            trials=trials,
        ),
    )
    print("Completed", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("records", "library", "speaker", "out", "whisper"):
        parser.add_argument(arg, type=Path)
    main(**vars(parser.parse_args()))
