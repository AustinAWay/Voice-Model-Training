"""Expand the Tiny-Voca corpus using verified local narration at its original rate."""
import argparse
from difflib import SequenceMatcher
import hashlib
import json
import re
import sqlite3
import unicodedata
import wave

from pilot import OUTPUT, fingerprint, save_json
from six_emotions import CUES, verified_rows

ROOT = OUTPUT.resolve()
RUN = ROOT / "student/darian-tiny-voca-wide"
PILOT = ROOT / "student/darian-tiny-voca"
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)


def normalize(word):
    return unicodedata.normalize("NFKC", word.replace("’", "'")).casefold()


def key(text):
    return " ".join(normalize(m.group()) for m in WORD.finditer(text))


def boundaries(audio, cache):
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from chapter_features import aligner

    if cache.is_file():
        return json.loads(cache.read_text())
    rate, pcm = wavfile.read(audio)
    if rate != 24000 or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError(f"Expected mono PCM16 at 24 kHz in {audio}")
    signal = resample_poly(pcm.astype(np.float32) / 32768, 2, 3)
    segments, _ = aligner().transcribe(signal, language="en", beam_size=1,
                                      word_timestamps=True, condition_on_previous_text=False)
    found = [(normalize(m.group()), w.start, w.end) for s in segments for w in s.words
             for m in WORD.finditer(w.word)]
    save_json(cache, found)
    return found


def phrases(text, heard):
    """Cut exact transcript matches, favoring acoustic gaps and punctuation."""
    words = list(WORD.finditer(text))
    labels = [normalize(m.group()) for m in words]
    matching = SequenceMatcher(None, labels, [w for w, _, _ in heard], autojunk=False)
    for i, j, count in matching.get_matching_blocks():
        stop = i + count
        while i < stop:
            k = i
            candidates = []
            while k < stop and heard[j+k-i][2] - heard[j][1] <= 11 and k-i < 32:
                k += 1
                last = k == stop
                a = words[k-1].end()
                gap = text[a:words[k].start()] if k < len(words) else text[a:]
                silence = heard[j+k-i][1] - heard[j+k-i-1][2] if j+k-i < len(heard) else 0
                if k-i >= 4:
                    if not last and heard[j+k-i][1] < heard[j+k-i-1][2]:
                        continue  # One ASR timestamp can cover multiple transcript tokens.
                    title = labels[k-1] in {"mr", "mrs", "ms", "dr", "st"}
                    if title and not last:
                        continue
                    end_mark = re.search(r"[.!?]", gap)
                    rank = 3 if end_mark else 2 if silence >= .17 else 1 if re.search(r"[,;:]", gap) else 0
                    candidates.append((rank, k))
                    if rank == 3 or last:
                        break
            if not candidates:
                i += 1
                j += 1
                continue
            _, end = max(candidates)
            right = j + end-i
            tail = words[end].start() if end < len(words) else len(text)
            sentence = text[words[i].start():tail].strip().rstrip('“‘"').strip()
            lo = heard[j][1]
            hi = heard[right-1][2]
            if j:
                lo -= max(0, min(.12, (lo-heard[j-1][2])/2))
            if right < len(heard):
                hi += max(0, min(.15, (heard[right][1]-hi)/2))
            if hi - lo >= .65 and re.search(r'[a-zA-Z]', sentence):
                yield i, end, lo, hi, sentence
            i, j = end, right


def write_excerpt(source, path, start, stop):
    source.setpos(min(source.getnframes(), round(start*24000)))
    pcm = source.readframes(max(0, round(stop*24000)-source.tell()))
    temp = path.with_suffix(".part")
    with wave.open(str(temp), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", ""))
        output.writeframes(pcm)
    temp.replace(path)


def inputs():
    six = verified_rows()
    live = json.loads((ROOT/"live/manifest.json").read_text())
    six_meta = json.loads((ROOT/"six-emotions/manifest.json").read_text())
    if live["voice"] != six_meta["voice"] or live["model"] != six_meta["model"]:
        raise ValueError("The recordings use different teacher voices or models.")
    chapters = json.loads((ROOT/"student-data/manifest.json").read_text())
    held_texts = {key(r["transcript"]) for r in six+live["scripts"] if r["split"] != "train"}
    held_authors = {r["source"].split("_")[0] for r in six if r["split"] != "train" and r["source"] != "original"}
    groups = {s: [] for s in ("train", "validation", "test")}

    def add(split, identifier, text, style, audio, origin, text_id):
        if split == "train" and key(text) in held_texts:
            return
        groups[split].append(dict(id=identifier, text=text, voice_id=style, audio=str(audio),
                                  origin=origin, text_id=str(text_id), split=split))

    for row in six:
        split = "validation" if row["split"] == "dev" else row["split"]
        add(split, row["id"], row["transcript"], row["cue"], ROOT/"six-emotions"/(row["id"]+".wav"),
            row["source"], row["scene"])
    with sqlite3.connect(f"file:{ROOT}/live/ledger.sqlite?mode=ro", uri=True) as db:
        hashes = dict(db.execute("SELECT id, sha FROM clips UNION ALL SELECT id, sha FROM expansion"))
    for row in live["scripts"]:
        if row["split"] == "train" and row["offset"] == 0:
            audio = ROOT/"live"/(row["id"]+".wav")
            if fingerprint(audio) != hashes[row["id"]]:
                raise ValueError(f"Checksum mismatch for {audio}")
            add("train", row["id"], row["transcript"], row["cue"], audio, "live", row["scene"])
    excerpts, cache = RUN/"excerpts", RUN/"timestamps"
    for directory in (excerpts, cache):
        directory.mkdir(exist_ok=True, parents=True)
    for row in chapters:
        identifier = row["id"]
        if row["split"] != "train" or row["source"].split("_")[0] in held_authors or not hashes.get(identifier):
            continue
        audio = ROOT/"student-data"/(identifier+".wav")
        digest = fingerprint(audio)
        if digest != hashes[identifier]:
            raise ValueError(f"Checksum mismatch for {audio}")
        heard = boundaries(audio, cache/f"{identifier}-{digest}.json")
        size = len(groups["train"])
        with wave.open(str(audio)) as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (24000, 1, 2):
                raise ValueError(f"Unexpected WAV format in {audio}")
            for first, end, lo, hi, phrase in phrases(row["transcript"], heard):
                clip = f"{identifier}-{first:03d}-{end:03d}"
                path = excerpts/(clip+".wav")
                write_excerpt(source, path, lo, hi)
                add("train", clip, phrase, row["cue"], path, row["source"], identifier)
        print(identifier, len(groups["train"])-size, "excerpts", flush=True)
    config = json.loads((PILOT/"config.json").read_text())
    config["speakers"] = list(CUES) + sorted({r["voice_id"] for r in groups["train"]}-set(CUES))
    save_json(RUN/"config.json", config)
    for split, rows in groups.items():
        dest = RUN/f"{split}.jsonl"
        temp = dest.with_suffix(".tmp")
        temp.write_text("".join(json.dumps(r)+"\n" for r in rows))
        temp.replace(dest)
    print({s:len(rows) for s,rows in groups.items()}, config["speakers"], flush=True)


def annotate():
    from darian_voca import upstream
    for split in ("validation", "test", "train"):
        upstream("prepare", "--config", RUN/"config.json", "--inputs", RUN/f"{split}.jsonl",
                 "--split", split, "--output", RUN/"features", "--resume")
    revision = hashlib.sha256("".join(fingerprint(RUN/f"{s}.jsonl") for s in ("train", "validation", "test")).encode()).hexdigest()
    upstream("annotate", "--config", RUN/"config.json", "--features", RUN/"features", "--output", RUN/"annotations",
             "--dataset-revision", revision, "--device", "cpu", "--resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inputs", "annotate"))
    args = parser.parse_args()
    (inputs if args.stage == "inputs" else annotate)()
