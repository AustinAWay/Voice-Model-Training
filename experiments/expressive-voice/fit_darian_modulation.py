"""Estimate spectral contrast from the aligned training features of the envelope experiment."""
import argparse
import json
import math
from pathlib import Path

import torch
from tiny_voca.config import Config
from tiny_voca.train import atomic_save

from darian_envelope import ModulationHead
from pilot import fingerprint


def fit(parent, cache, manifest, output, strengths=(.5, 1.)):
    torch.set_num_threads(2)
    stored = torch.load(cache, weights_only=True)
    if stored["recipe"]["parent"] != fingerprint(parent) or stored["recipe"]["train"] != fingerprint(manifest):
        raise ValueError("The training manifest and parent must match the feature cache.")
    _, native, target, active = stored["arrays"]
    state = torch.load(parent, weights_only=True)
    head = ModulationHead(Config.from_dict(state['config']))
    rows = [json.loads(line) for line in manifest.read_text().split('\n') if line.strip()]
    offset = 0
    ratios = []
    for row in rows:
        if row['split'] != 'train':
            raise ValueError("Expected training features")
        n = row['frames']
        span = slice(offset,offset+n)
        offset += n
        weight = active[span].float()[None,None,:,None]
        moments = []
        for tensor in (native,target):
            components = head.components(tensor[None,span].float().clamp(-8,6))
            mean = (components * weight).sum(2,keepdim=True) / weight.sum(2,keepdim=True).clamp_min(1)
            moments.append(((components-mean).square()*weight).sum(2))
        ratios.append(((moments[1]+.01*n)/(moments[0]+.01*n)).sqrt()[0])
    if offset != len(native):
        raise ValueError("Inconsistent cached frame count")
    ratio = torch.stack(ratios).median(0).values.clamp(.55,1.85)
    output.mkdir(exist_ok=True,parents=True)
    for strength in strengths:
        head.delta.copy_(strength*(ratio-1))
        atomic_save(dict(state,envelope_modulation=head.state_dict(), modulation_strength=strength,
                         modulation_parent=stored["recipe"]["parent"]),output/f"voice-{strength:.1f}.pt")
    print("Median training contrast ratios by modulation component",ratio.median(1).values.tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","cache","manifest","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--strengths", type=float, nargs="+", default=[.5,1.])
    a=p.parse_args()
    if any(not math.isfinite(strength) or strength <= 0 for strength in a.strengths):
        p.error("Choose finite positive contrast strengths.")
    if len({f"{s:.1f}" for s in a.strengths}) != len(a.strengths):
        p.error("Choose strengths with distinct output names at one decimal place.")
    fit(a.parent,a.cache,a.manifest,a.output,a.strengths)
