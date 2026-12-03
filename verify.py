"""Check sources, split separation, and predictions from freshly loaded weights."""

from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
from build_data import ROOT, line_key
from interpreter import read, load, encode, infer, STYLE

for folder, expected in [("sources", 22), ("reserve-sources", 4)]:
    manifests = list((ROOT / folder).glob("*/manifest.json"))
    assert len(manifests) == expected
    for path in manifests:
        for name, h in json.loads(path.read_text())["sha256"].items():
            assert sha256((path.parent / name).read_bytes()).hexdigest() == h, (
                path.parent / name
            )
audit = json.loads((ROOT / "data/audit.json").read_text())
splits = {name: read(name) for name in audit}
for a, rows in splits.items():
    assert len(rows) == audit[a]["rows"]
    assert (
        sha256((ROOT / "data" / f"{a}.jsonl").read_bytes()).hexdigest()
        == audit[a]["sha256"]
    )
    for b, other in splits.items():
        if a == b:
            continue
        assert not ({r["book"] for r in rows} & {r["book"] for r in other})
        assert not (
            {line_key(r["line"]) for r in rows} & {line_key(r["line"]) for r in other}
        )
    pairs = {}
    for r in rows:
        if r["kind"] == "paired":
            pairs.setdefault(r["id"].rsplit("/", 1)[0], []).append(r)
    for pair in pairs.values():
        assert (
            len(pair) == 2
            and pair[0]["line"] == pair[1]["line"]
            and pair[0]["style"] != pair[1]["style"]
        )
reserve = [
    json.loads(s) for s in (ROOT / "data/human-reserve.jsonl").read_text().splitlines()
]
assert len({r["id"] for r in reserve}) == 200
assert not {line_key(r["line"]) for r in reserve} & {
    line_key(r["line"]) for rows in splits.values() for r in rows
}
assert len(splits["train"]) == 1000
for kind in ["jev-like", "bigru"]:
    m, v = load(kind)
    rows = splits["test"]
    x, _, _ = encode(rows, v)
    style, _ = infer(m, x)
    saved = [
        json.loads(l)
        for l in (ROOT / "models" / f"{kind}-predictions.jsonl")
        .read_text()
        .splitlines()
    ]
    assert len(saved) == len(rows)
    assert all(
        r["id"] == o["id"] and STYLE[p] == o["predicted"]
        for r, p, o in zip(rows, style.argmax(1).tolist(), saved)
    )
    counts = Counter(r["expected"] == r["predicted"] for r in saved)
    print(kind, counts[True], "correct of", len(rows))
print(
    "Passed source hashes, split checks, contrast pairs, human reserve and prediction replay."
)
