"""Continue training the two local blend taggers on the expanded span labels."""

import json
import random
from hashlib import sha256
import torch
from torch import nn
from torch.nn import functional as F
from interpreter import ROOT, STYLE, LEVEL, tokens
from timeline import Tagger, WORD
from blends import pack, load_blend

DATA = ROOT / "data/expanded"
OUT = ROOT / "models/expanded"
# Label order of the frozen 28-emotion checkpoints.
LABELS = STYLE + sorted(
    set(json.loads((DATA / "audit.json").read_text())["train"]["span_counts"])
    - set(STYLE)
    - {"awe", "boredom", "jealousy", "loneliness"}
)


def records(split):
    return [json.loads(l) for l in (DATA / f"{split}.jsonl").read_text().splitlines()]


def prep(row):
    spans = [
        (
            tokens(s["text"]),
            sum(1 << LABELS.index(e) for e in s["emotions"]),
            LEVEL.index(s["intensity"]) if s["intensity"] else -100,
        )
        for s in row["spans"]
    ]
    return tokens(" ".join(row["before"])), spans, tokens(" ".join(row["after"]))


def model_for(kind, v):
    model = Tagger(len(v), kind)
    model.style = nn.Linear(model.style.in_features, len(LABELS))
    model.labels = LABELS
    return model


def load_expanded(kind):
    c = torch.load(OUT / f"{kind}.pt", weights_only=True)
    assert c["labels"] == LABELS
    m = model_for(kind, c["vocab"])
    m.load_state_dict(c["state"])
    m.cutoff = c["cutoff"]
    m.eval()
    return m, c["vocab"]


@torch.inference_mode()
def span_predictions(m, v, rows):
    results = []
    m.eval()
    for row in rows:
        a = prep(row)
        x, g, _, _ = pack([a], v)
        ps = m(x, g)[0][0].sigmoid()
        k = min(len(a[0]), 48) + 2
        for span, (part, _, _) in zip(row["spans"], a[1]):
            ix = [k + i for i, w in enumerate(part) if WORD.fullmatch(w)]
            k += len(part)
            if ix:
                results.append(
                    (row["id"], set(span["emotions"]), ps[ix].mean(0).tolist())
                )
    return results


def measure(results, cut, labels):
    stats = {}
    for group, fn, allowed in [
        ("old_blend", lambda i: i.startswith("blends/"), STYLE),
        ("new_full", lambda i: i.startswith("scenes/"), LABELS),
        ("changes", lambda i: i.startswith("changes/"), STYLE),
    ]:
        tp = fp = fn_count = n = exact = mixed = hit = 0
        for rid, gold, scores in results:
            if not fn(rid):
                continue
            pred = {e for e, s in zip(labels, scores) if e in allowed and s >= cut}
            n += 1
            exact += pred == gold
            mixed += len(gold) > 1
            hit += len(gold) > 1 and pred == gold
            tp += len(gold & pred)
            fp += len(pred - gold)
            fn_count += len(gold - pred)
        stats[group] = dict(
            spans=n,
            exact=exact,
            mixed=mixed,
            mixed_exact=hit,
            micro_f1=2 * tp / max(1, 2 * tp + fp + fn_count),
        )
    return stats


def fit(kind, train, dev, test):
    torch.manual_seed(720)
    rng = random.Random(720)
    old, v0 = load_blend(kind)
    v = v0.copy()
    inputs = [prep(r) for r in train]
    for before, spans, after in inputs:
        for w in before + after + [w for part, _, _ in spans for w in part]:
            if w not in v:
                v[w] = len(v)
    m = model_for(kind, v)
    state = old.state_dict()
    with torch.no_grad():
        m.embedding.weight[: len(v0)].copy_(state.pop("embedding.weight"))
        m.style.weight[: len(STYLE)].copy_(state.pop("style.weight"))
        m.style.bias[: len(STYLE)].copy_(state.pop("style.bias"))
        m.style.bias[len(STYLE) :].fill_(-2.5)
    m.load_state_dict(state, strict=False)
    optimizer = torch.optim.AdamW(m.parameters(), lr=0.0008)
    best = -1
    indices = []
    for i, r in enumerate(train):
        indices.extend(
            [i]
            * (
                10
                if r["id"].startswith("scenes/")
                else 3
                if r["annotation_source"] == "authored_spans"
                else 1
            )
        )
    for epoch in range(1, 9):
        rng.shuffle(indices)
        m.train()
        for off in range(0, len(indices), 32):
            ix = indices[off : off + 32]
            x, g, y, z = pack([inputs[i] for i in ix], v)
            s, l = m(x, g)
            truth = ((y.unsqueeze(-1) >> torch.arange(len(LABELS))) & 1).bool()
            # Unassessed fine labels are unknown. Direction-only rows have one known positive.
            mask = truth.clone()
            for j, i in enumerate(ix):
                row = train[i]
                if row["id"].startswith("scenes/"):
                    mask[j] = True
                elif row["annotation_source"] != "exact_stage_direction":
                    mask[j, :, : len(STYLE)] = True
            mask &= (y >= 0).unsqueeze(-1)
            loss = F.binary_cross_entropy_with_logits(s[mask], truth[mask].float())
            if z.ne(-100).any():
                loss += 0.25 * F.cross_entropy(l.transpose(1, 2), z)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2)
            optimizer.step()
        scored = span_predictions(m, v, dev)
        for cut in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
            stats = measure(scored, cut, LABELS)
            metric = sum(x["micro_f1"] for x in stats.values()) / 3
            if metric > best:
                best = metric
                torch.save(
                    dict(
                        state=m.state_dict(),
                        vocab=v,
                        labels=LABELS,
                        epoch=epoch,
                        cutoff=cut,
                    ),
                    OUT / f"{kind}.pt",
                )
    m, v = load_expanded(kind)
    return dict(
        old=measure(span_predictions(old, v0, test), old.cutoff, STYLE),
        new=measure(span_predictions(m, v, test), m.cutoff, LABELS),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    train = records("train")
    dev, test = [
        [r for r in records(split) if r["annotation_source"] == "authored_spans"]
        for split in ["validation", "test"]
    ]
    assert not {r["line"].lower().strip() for r in train} & {
        r["line"].lower().strip() for r in test
    }
    report = {k: fit(k, train, dev, test) for k in ["jev-like", "bigru"]}
    report["data_sha256"] = {
        s: sha256((DATA / f"{s}.jsonl").read_bytes()).hexdigest()
        for s in ["train", "validation", "test"]
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
