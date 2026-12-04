"""Calibrate each style's vocal register from paired, training-only pitch measurements."""
import argparse
import json
import math
from pathlib import Path

import torch
from tiny_voca.train import atomic_save


def export(parent, measurements, destination):
    state = torch.load(parent, weights_only=True)
    if "register_semitones" in state:
        raise ValueError("Choose a voice with its original register")
    reports = json.loads(measurements.read_text())
    delivery = {key: dict(value) for key, value in state.get("delivery", {}).items()}
    adjustments = {}
    for style, values in reports.items():
        if style not in state["config"]["speakers"]:
            raise ValueError(f"Unknown style {style}")
        count = values["clips"]
        offset = values["offset_semitones"]
        if count < 1 or not math.isfinite(offset):
            raise ValueError(f"Invalid register estimate for {style}")
        # Shrink small style groups toward the trained register.
        offset = min(2.5,max(-2.5,offset)) * count / (count + 8)
        if abs(offset) < .25:
            continue
        adjustments[style] = offset
        controls = delivery.setdefault(style,{})
        controls["pitch_shift"] = controls.get("pitch_shift",0.) + offset*math.log(2)/12
    destination.parent.mkdir(exist_ok=True,parents=True)
    atomic_save(dict(state, delivery=delivery, register_semitones=adjustments),destination)
    print(adjustments)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent","measurements","destination"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    export(args.parent,args.measurements,args.destination)
