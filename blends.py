"""Fit independent emotion scores and choose a cutoff on validation spans."""

import json
import random

import torch
from torch import nn

from interpreter import ROOT, STYLE, LEVEL, tokens, read
from timeline import Tagger, annotations, examples, make, WORD

DEST = ROOT / "models" / "blends"


def bitset(styles):
    return sum(1 << STYLE.index(s) for s in styles)


def dataset():
    rows = {}
    for line in (ROOT / "blends.tsv").read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        split, context, *chunks = line.split("|")
        spans = []
        for chunk in chunks:
            labels, text = chunk.split("/", 1)
            styles, level = labels.split()
            spans.append(
                (
                    tokens(text),
                    0 if styles == "none" else bitset(styles.split("+")),
                    LEVEL.index(level),
                )
            )
        rows.setdefault(split, []).append((tokens(context), spans, []))
    return rows


def pack(rows, v):
    data = []
    for left, spans, right in rows:
        seq = [w for part, _, _ in spans for w in part]
        ids, regions, k = make(left, seq, right, v)
        labels = [-1] * len(ids)
        levels = [-100] * len(ids)
        for part, mask, level in spans:
            for w in part:
                if WORD.fullmatch(w):
                    labels[k] = mask
                    levels[k] = level
                k += 1
        data.append((ids, regions, labels, levels))
    return [
        nn.utils.rnn.pad_sequence(
            [torch.tensor(x[i]) for x in data],
            batch_first=True,
            padding_value=[0, 0, -1, -100][i],
        )
        for i in range(4)
    ]


def bits(y):
    return ((y.unsqueeze(-1) >> torch.arange(len(STYLE))) & 1).bool()


@torch.inference_mode()
def span_scores(m, v, rows):
    m.eval()
    x, g, _, _ = pack(rows, v)
    s = m(x, g)[0].sigmoid()
    scores = []
    truth = []
    for i, (before, spans, _) in enumerate(rows):
        j = min(len(before), 48) + 2
        for part, mask, _ in spans:
            ix = [j + k for k, w in enumerate(part) if WORD.fullmatch(w)]
            scores.append(s[i, ix].mean(0))
            truth.append(mask)
            j += len(part)
    return torch.stack(scores), bits(torch.tensor(truth))


def fit(kind):
    torch.manual_seed(55)
    rng = random.Random(55)
    d = dataset()
    c = torch.load(ROOT / "models" / "timeline" / f"{kind}.pt", weights_only=True)
    v = c["vocab"].copy()
    for left, spans, _ in d["train"]:
        for word in left + [w for part, _, _ in spans for w in part]:
            if word not in v:
                v[word] = len(v)
    m = Tagger(len(v), kind)
    with torch.no_grad():
        m.embedding.weight[: len(c["vocab"])].copy_(c["state"].pop("embedding.weight"))
    m.load_state_dict(c["state"], strict=False)

    def single(rows):
        return [(a, [(w, 1 << s, l) for w, s, l in spans], b) for a, spans, b in rows]

    rows = (
        single(examples(read("train")))
        + single(annotations()["train"]) * 3
        + d["train"] * 12
    )
    opt = torch.optim.AdamW(m.parameters(), lr=0.0012)
    best = -1
    for epoch in range(8):
        rng.shuffle(rows)
        m.train()
        for off in range(0, len(rows), 32):
            x, g, y, z = pack(rows[off : off + 32], v)
            s, l = m(x, g)
            mask = y >= 0
            loss = nn.functional.binary_cross_entropy_with_logits(
                s[mask], bits(y[mask]).float()
            )
            if z.ne(-100).any():
                loss += 0.25 * nn.functional.cross_entropy(l.transpose(1, 2), z)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2)
            opt.step()
        scores, truth = span_scores(m, v, d["validation"])
        for cutoff in [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
            pred = scores >= cutoff
            score = (2 * (pred & truth).sum() / (pred.sum() + truth.sum())).item()
            if score > best:
                best = score
                torch.save(
                    dict(state=m.state_dict(), vocab=v, cutoff=cutoff),
                    DEST / f"{kind}.pt",
                )
    m, v = load_blend(kind)
    scores, truth = span_scores(m, v, d["test"])
    pred = scores >= m.cutoff
    mixed = truth.sum(1) > 1
    exact = (pred == truth).all(1)
    return dict(
        test_spans=len(truth),
        mixed_spans=int(mixed.sum()),
        mixed_exact=int(exact[mixed].sum()),
        exact=int(exact.sum()),
        false_blends=int(((pred.sum(1) > 1) & ~mixed).sum()),
        cutoff=m.cutoff,
        rows=[
            dict(
                expected=[s for s, yes in zip(STYLE, t) if yes],
                predicted=[s for s, yes in zip(STYLE, p) if yes],
            )
            for t, p in zip(truth, pred)
        ],
    )


def load_blend(kind):
    c = torch.load(DEST / f"{kind}.pt", weights_only=True)
    m = Tagger(len(c["vocab"]), kind)
    m.load_state_dict(c["state"])
    m.cutoff = c["cutoff"]
    m.eval()
    return m, c["vocab"]


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    report = {k: fit(k) for k in ["jev-like", "bigru"]}
    (DEST / "test.json").write_text(json.dumps(report, indent=2))
    print({k: {a: b for a, b in v.items() if a != "rows"} for k, v in report.items()})
