"""Compare the two public Tiny-Voca checkpoints in memory, without saving user inputs."""
import argparse
import json
from pathlib import Path

import torch

from darian_voca import ASSETS, STUDENT
from pilot import fingerprint
from speak_darian import load_voice, speak_text
from voice_tester import create_server

HERE = Path(__file__).parent


class PublicComparison:
    def __init__(self):
        record = json.loads((HERE / "darian-multirate-result.json").read_text())["experiments"][-1]
        self.models = {}
        for mode, path, key in (
            ("compact", STUDENT / "public-compact/voice-00150.pt", "trained"),
            ("original", ASSETS / "tiny-voca.pt", "parent"),
        ):
            if fingerprint(path) != record[key + "_sha256"]:
                raise ValueError(f"Expected the benchmarked {mode} public checkpoint.")
            self.models[mode] = load_voice(path, ASSETS / "phonemizer")

    @torch.inference_mode()
    def say(self, text, style, mode):
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            raise ValueError("Enter up to 500 characters of English text.")
        if mode not in ("compact", "original") or style not in ("F2", "M2"):
            raise ValueError("Choose a listed model and voice.")
        if not any(c.isascii() and c.isalnum() for c in text):
            raise ValueError("Enter some English words or numbers.")
        samples, _ = speak_text(self.models[mode], text.strip(), style, seed=73)
        if len(samples) < 480 or not torch.isfinite(samples).all() or samples.abs().max() < 1e-7:
            raise ValueError("Unable to read this script. Try a shorter sentence.")
        return samples


def sandbox(listener, port=3000, host="127.0.0.1"):
    choices = [("compact", "Compact"), ("original", "Original")]
    return create_server(
        listener, port, host=host, styles_list=["M2", "F2"], choices=choices,
        title="Voice Lab", comparison_paths=choices, comparison_template=HERE / "multirate_sandbox.html"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with sandbox(PublicComparison(), args.port, args.host) as server:
        print(f"Voice Lab ready on {server.server_address}", flush=True)
        server.serve_forever()
