"""Synthesize English text locally with a Darian Tiny-Voca export."""
import argparse
import os
from pathlib import Path
import wave

import torch
from tiny_voca.infer import load_model, speak_text as upstream_speak
from tiny_voca.text import set_frontend


def load_voice(path, phonemizer):
    os.environ["DIZIONE_DATA"] = str(phonemizer)
    set_frontend("own")
    model = load_model(path)
    metadata = torch.load(path, map_location="cpu", weights_only=True)
    model.delivery = metadata.get("delivery", {})
    return model


def speak_text(model, text, style, seed=73):
    controls = getattr(model, "delivery", {}).get(style, {})
    return upstream_speak(model, text, style, seed=seed, **controls)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="English text. Quote a passage containing spaces.")
    parser.add_argument("--style", default="curious")
    parser.add_argument("--checkpoint", type=Path, default=here / "darian.pt")
    parser.add_argument("--phonemizer", type=Path, default=here / "phonemizer")
    parser.add_argument("--output", type=Path, default=Path("reading.wav"))
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    torch.set_num_threads(2)
    voice = load_voice(args.checkpoint, args.phonemizer)
    if args.style not in voice.config.speakers:
        parser.error("Choose a style from " + ", ".join(voice.config.speakers))
    samples, _ = speak_text(voice, args.text, args.style, seed=args.seed)
    pcm = (samples * 32767).round().short().numpy().astype("<i2", copy=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(args.output), "wb") as dest:
        dest.setparams((1, 2, voice.config.sample_rate, 0, "NONE", ""))
        dest.writeframes(pcm.tobytes())
    print(f"Saved {len(pcm) / voice.config.sample_rate:.2f} seconds to {args.output}")


if __name__ == "__main__":
    main()
