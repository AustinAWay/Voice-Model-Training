"""Local phrase-level inference using the pinned GoEmotions checkpoint."""
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

folder = Path(__file__).resolve().parent / "models/goemotions"
labels = json.loads((folder / "config.json").read_text())["id2label"]
tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
tokenizer.no_padding()
tokenizer.no_truncation()
options = ort.SessionOptions()
options.intra_op_num_threads = 2
session = ort.InferenceSession(str(folder / "model_quantized.onnx"), options,
                               providers=["CPUExecutionProvider"])
boundary = re.compile(r"(?<=[.!?;])\s+|\n+|(?<=,)\s+(?=(?:but|yet|although|however)\b)|\s+(?=(?:but|yet)\s+I\b)", re.I)


def interpret(line):
    spans = []
    start = 0
    for end in [m.end() for m in boundary.finditer(line)] + [len(line)]:
        phrase = line[start:end].rstrip()
        if phrase.strip():
            encoded = tokenizer.encode(phrase)
            if len(encoded.ids) > 512:
                raise ValueError("A single phrase exceeds the 512-token model limit. Split it into shorter sentences.")
            ids = np.array([encoded.ids], dtype=np.int64)
            logits = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
            scores = {labels[str(i)]: float(p) for i, p in enumerate(1 / (1 + np.exp(-logits)))}
            emotions = {k: v for k, v in sorted(scores.items(), key=lambda x: -x[1])
                        if k != "neutral" and v >= 0.5 and v > scores["neutral"]}
            spans.append(dict(start=start, end=start + len(phrase), text=phrase, emotions=emotions))
        start = end
    return spans
