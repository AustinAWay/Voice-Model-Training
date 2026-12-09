"""Measure the effects of training and pulse alignment with matched held-out inputs."""
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import torch
from darian_phase_clock import FrozenMagnitude
from fit_aligned_phase import PulsePhase, context, join_frames, spectral_error, targets
from render_compact_decoder import sha

def check(base, name):
    torch.set_num_threads(2)
    out = base/"student"/name
    corpus = base/"student/darian-tiny-voca-wide"
    result = json.loads((out/"result.json").read_text())
    saved = torch.load(out/"decoder.pt", weights_only=True)
    magnitude = FrozenMagnitude(saved["magnitude_config"])
    magnitude.load_state_dict(saved["magnitude"])
    torch.manual_seed(result["seed"])
    initial = PulsePhase()
    model = PulsePhase()
    model.load_state_dict(saved["phase"])
    rows = [json.loads(s) for s in (corpus/"annotations/validation.jsonl").read_text().splitlines()]
    window = torch.hann_window(1024)
    with torch.inference_mode():
        for score, row in zip(result["rows"], rows, strict=True):
            assert score["id"] == row["id"]
            data = torch.load(corpus/"features"/row["path"], weights_only=True)
            mel = data["mel"]
            amp = magnitude(mel[None])[0].T.exp()
            ref = torch.stft(data["wave"].flatten(),1024,256,window=window,
                             pad_mode="constant",return_complex=True)
            target = torch.istft(torch.polar(amp.T,ref.angle()),1024,256,window=window)
            def metric(direction):
                return spectral_error(join_frames(amp,direction),target)
            assert abs(metric(model(context(mel))) - score["G"]) < 1e-5
            score["untrained"] = metric(initial(context(mel)))
            direction, _ = targets(data["wave"].flatten(),window)
            score["recorded_aligned_phase"] = metric(direction)
    page = base/"vocos-audition-20261207"/name
    import hashlib
    served = {}
    for path in [page/"index.html", *sorted(page.glob("*.wav"))]:
        with urlopen("http://127.0.0.1:18789/"+name+"/"+path.name, timeout=5) as response:
            assert hashlib.sha256(response.read()).hexdigest() == sha(path)
        served[path.name] = sha(path)
    assert len(served) == 10
    result["served_files"] = served
    keys = ("F","G","untrained","recorded_aligned_phase")
    result["mean_spectral_error"] = {k:sum(r[k] for r in result["rows"])/len(rows) for k in keys}
    result["scoring"] = "Mean of per-utterance relative linear magnitude errors at 256/512/1024/2048 FFT against frozen magnitude plus recording phase. Lower is closer."
    result["G_better_than_F_count"] = sum(r["G"] < r["F"] for r in result["rows"])
    print(result["mean_spectral_error"],result["G_better_than_F_count"])
    (out/"checked-result.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__ == "__main__":
    check(Path(sys.argv[1]),sys.argv[2])
