"""Train the upstream Tiny-Voca architecture on the local six-style Darian corpus."""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys

from tiny_voca.config import Config

from pilot import OUTPUT, fingerprint, save_json
from six_emotions import CUES, DEST, verified_rows

STUDENT = OUTPUT / "student"
RUN = STUDENT / "darian-tiny-voca"
ASSETS = STUDENT / "tiny-voca-assets"
UPSTREAM = "b1088725a65b55253ff225bff693a2929ed95c71"


def load_checkpoint(path):
    from tiny_voca.infer import load_model
    from tiny_voca.text import set_frontend
    os.environ["DIZIONE_DATA"] = str(ASSETS/"phonemizer")
    set_frontend("own")
    return load_model(path)


def playground_voice(path):
    from tiny_voca.infer import speak_text
    model = load_checkpoint(path)
    def speak(text):
        tags = re.findall(r"\[([^\]]+)\]", text)
        cue = tags[0].lower() if tags else "curious"
        if cue not in CUES or any(tag.lower() != cue for tag in tags) or (tags and not text.lstrip().startswith("[")):
            raise ValueError("Choose one of the six styles at the beginning of this reading.")
        script = re.sub(r"\[[^\]]+\]", "", text).strip()
        samples, _ = speak_text(model, script, cue, seed=73)
        return (samples.numpy().clip(-1, 1)*32767).round().astype("<i2")
    return speak


def prepare_inputs():
    RUN.mkdir(parents=True, exist_ok=True)
    rows = verified_rows()
    groups = {"train": [], "validation": [], "test": []}
    for row in rows:
        split = {"dev": "validation"}.get(row["split"], row["split"])
        groups[split].append(dict(id=row["id"], text=row["transcript"], text_id=row["scene"],
                                  voice_id=row["cue"], audio=str(DEST/(row["id"]+".wav")),
                                  origin=row["source"], split=split))
    for split, records in groups.items():
        (RUN/(split+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in records))
    save_json(RUN/"config.json", Config(speakers=CUES).to_dict())


def upstream(module, *args):
    env = dict(os.environ, TINY_VOCA_FRONTEND="own", DIZIONE_DATA=str(ASSETS/"phonemizer"),
               HF_HOME=str(ASSETS/"hf"), HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="3", NUMBA_CACHE_DIR=str(RUN/"numba-cache"))
    subprocess.run([sys.executable, "-m", "tiny_voca."+module, *map(str, args)], env=env, check=True)


def run(steps):
    prepare_inputs()
    features, annotations, fit = RUN/"features", RUN/"annotations", RUN/"fit"
    for split in ("train", "validation", "test"):
        upstream("prepare", "--inputs", RUN/(split+".jsonl"), "--config", RUN/"config.json",
                 "--split", split, "--output", features, "--resume")
    upstream("annotate", "--features", features, "--config", RUN/"config.json",
             "--output", annotations, "--dataset-revision", fingerprint(DEST/"manifest.json"),
             "--device", "cpu", "--resume")
    resume = ["--resume", fit/"last.pt"] if (fit/"last.pt").exists() else []
    upstream("train", "--train", annotations/"train.jsonl", "--validation", annotations/"validation.jsonl",
             "--output", fit, "--device", "cpu", "--config", RUN/"config.json", "--steps", steps,
             "--batch-frames", 900, "--max-batch", 4, "--warmup", 40, "--teacher-hold", 60,
             "--teacher-ramp", 300, "--teacher-final", 0, "--gan-start", 400, "--gan-ramp", 200,
             "--validation-size", 6, "--save-every", 100, "--keep-every", 1000, "--log-every", 20,
             "--max-seconds", 86400, *resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    with (STUDENT/"compute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.steps)
