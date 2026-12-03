"""Train the two CPU interpreters, score held-out plays, or predict one line."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import re
import statistics
import time

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parent
STYLE = ["amused", "anxious", "hostile", "sad", "surprised", "warm"]
LEVEL = ["mild", "strong"]
SEED = 2026
MODEL_DIR = ROOT / "models"
torch.set_num_threads(2)


def read(split):
    return [
        json.loads(l)
        for l in (ROOT / "data" / f"{split}.jsonl").read_text().splitlines()
    ]


def tokens(s):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[!?.,;:—]", s.lower().replace("’", "'"))


def words(row, context=True):
    before = tokens(" ".join(row["before"]))[-48:] if context else []
    after = tokens(" ".join(row["after"]))[:48] if context else []
    return (
        ["<start>"]
        + before
        + ["<line>"]
        + tokens(row["line"])[:64]
        + ["</line>"]
        + after
        + ["<end>"]
    )


def encode(rows, vocab, use_context=True):
    seq = [torch.tensor([vocab.get(w, 1) for w in words(r, use_context)]) for r in rows]
    x = nn.utils.rnn.pad_sequence(seq, batch_first=True)
    y = torch.tensor([STYLE.index(r["style"]) for r in rows])
    z = torch.tensor(
        [LEVEL.index(r["intensity"]) if r.get("intensity") else -1 for r in rows]
    )
    return x, y, z


class Interpreter(nn.Module):
    def __init__(self, size, kind):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Embedding(size, 48, padding_idx=0)
        self.region = nn.Embedding(3, 48)
        if kind == "jev-like":
            self.encoder = nn.Conv1d(48, 64, 3, padding=1)
        else:
            self.encoder = nn.GRU(48, 32, batch_first=True, bidirectional=True)
        self.questions = nn.Linear(64, 2, bias=False)
        self.style = nn.Linear(64, len(STYLE))
        self.level = nn.Linear(64, len(LEVEL))
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        keep = x.ne(0)
        # IDs 2 and 3 always delimit the marked phrase.
        region = x.eq(2).long().cumsum(1) + x.eq(3).long().cumsum(1)
        emb = self.dropout(self.embedding(x) + self.region(region)) * keep.unsqueeze(-1)
        if self.kind == "jev-like":
            hidden = self.encoder(emb.transpose(1, 2)).transpose(1, 2).tanh()
        else:
            packed = pack_padded_sequence(
                emb, keep.sum(1).cpu(), batch_first=True, enforce_sorted=False
            )
            hidden, _ = pad_packed_sequence(
                self.encoder(packed)[0], batch_first=True, total_length=x.shape[1]
            )
        weights = (
            self.questions(hidden).masked_fill(~keep.unsqueeze(-1), -1e8).softmax(1)
        )
        pooled = torch.bmm(weights.transpose(1, 2), hidden)
        return self.style(self.dropout(pooled[:, 0])), self.level(
            self.dropout(pooled[:, 1])
        )


def macro(gold, pred):
    present = set(gold)
    return sum(
        2
        * sum(a == b == k for a, b in zip(gold, pred))
        / (gold.count(k) + pred.count(k))
        for k in present
    ) / len(present)


def metrics(rows, p, q):
    ys = [STYLE.index(r["style"]) for r in rows]
    labeled = [i for i, r in enumerate(rows) if r["intensity"] is not None]
    return dict(
        n=len(rows),
        style_accuracy=sum(a == b for a, b in zip(ys, p)) / len(rows),
        style_macro_f1=macro(ys, p),
        intensity_n=len(labeled),
        intensity_accuracy=sum(LEVEL[q[i]] == rows[i]["intensity"] for i in labeled)
        / len(labeled)
        if labeled
        else None,
    )


@torch.inference_mode()
def infer(model, x):
    model.eval()
    outputs = [model(x[i : i + 32]) for i in range(0, len(x), 32)]
    return tuple(torch.cat([o[j] for o in outputs]).softmax(1) for j in range(2))


def load(kind):
    c = torch.load(MODEL_DIR / f"{kind}.pt", map_location="cpu", weights_only=True)
    m = Interpreter(len(c["vocab"]), kind)
    m.load_state_dict(c["state"])
    m.eval()
    return m, c["vocab"]


def train(kind):
    torch.manual_seed(SEED)
    random.seed(SEED)
    rows, dev = read("train"), read("validation")
    counts = Counter(w for r in rows for w in words(r))
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<line>", "</line>"])}
    for w in sorted(counts):
        if w not in vocab:
            vocab[w] = len(vocab)
    x, y, z = encode(rows, vocab)
    xd, *_ = encode(dev, vocab)
    m = Interpreter(len(vocab), kind)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    counts_y = y.bincount(minlength=len(STYLE)).float()
    style_loss = nn.CrossEntropyLoss(weight=(counts_y.mean() / counts_y).sqrt())
    level_loss = nn.CrossEntropyLoss()
    best = -1
    curve = []
    start = time.perf_counter()
    for epoch in range(1, 31):
        m.train()
        for ids in torch.randperm(len(rows)).split(32):
            xx = x[ids]
            xx = xx[:, : xx.ne(0).sum(1).max()]
            ps, pl = m(xx)
            mask = z[ids] >= 0
            loss = style_loss(ps, y[ids])
            if mask.any():
                loss = loss + 0.35 * level_loss(pl[mask], z[ids][mask])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2)
            opt.step()
        pred, inten = infer(m, xd)
        result = metrics(dev, pred.argmax(1).tolist(), inten.argmax(1).tolist())
        curve.append(result)
        if result["style_macro_f1"] > best:
            best = result["style_macro_f1"]
            best_epoch = epoch
            torch.save(
                dict(
                    state=m.state_dict(),
                    vocab=vocab,
                    kind=kind,
                    style=STYLE,
                    intensity=LEVEL,
                    epoch=epoch,
                ),
                MODEL_DIR / f"{kind}.pt",
            )
        if epoch - best_epoch >= 6:
            break
    print(kind, "trained", epoch, "epochs", flush=True)
    return dict(
        training_seconds=time.perf_counter() - start,
        chosen_epoch=best_epoch,
        validation_curve=curve,
    )


def evaluate(kind):
    model, vocab = load(kind)
    rows = read("test")
    gold = read("train")
    report = {}
    predictions = []
    for use_context in [True, False]:
        x, *_ = encode(rows, vocab, use_context)
        s, l = infer(model, x)
        p = s.argmax(1).tolist()
        q = l.argmax(1).tolist()
        split = {}
        for subset in ["all", "literary", "paired"]:
            ix = [
                i for i, r in enumerate(rows) if subset == "all" or r["kind"] == subset
            ]
            split[subset] = metrics(
                [rows[i] for i in ix], [p[i] for i in ix], [q[i] for i in ix]
            )
        groups = {}
        for i, r in enumerate(rows):
            if r["kind"] == "paired":
                groups.setdefault(r["id"].rsplit("/", 1)[0], []).append(
                    STYLE[p[i]] == r["style"]
                )
        split["paired_both_correct"] = sum(all(k) for k in groups.values())
        split["pairs"] = len(groups)
        report["full" if use_context else "line_only"] = split
        if use_context:
            predictions = [
                dict(
                    id=r["id"],
                    expected=r["style"],
                    predicted=STYLE[p[i]],
                    expected_intensity=r["intensity"],
                    predicted_intensity=LEVEL[q[i]],
                    probabilities=s[i].tolist(),
                )
                for i, r in enumerate(rows)
            ]
    prior = Counter(r["style"] for r in gold).most_common(1)[0][0]
    report["always_predict"] = prior
    report["prior_accuracy"] = sum(r["style"] == prior for r in rows) / len(rows)
    with torch.inference_mode():
        timed = [encode([r], vocab)[0] for r in rows[:100]]
        for t in timed[:10]:
            model(t)
        times = []
        for t in timed:
            start = time.perf_counter()
            model(t)
            times.append(1000 * (time.perf_counter() - start))
    report.update(
        parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_bytes=(MODEL_DIR / f"{kind}.pt").stat().st_size,
        forward_median_ms=statistics.median(times),
        forward_p95_ms=sorted(times)[94],
    )
    (MODEL_DIR / f"{kind}-predictions.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in predictions)
    )
    return report


def main():
    global SEED, MODEL_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("kind", choices=["jev-like", "bigru"])
    for key in ["before", "after", "line"]:
        parser.add_argument("--" + key, default="")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    SEED = args.seed
    if SEED != 2026:
        MODEL_DIR = ROOT / "models" / "replicates" / str(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        result = train(args.kind)
        result.update(evaluate(args.kind))
        result.update(
            seed=SEED,
            torch=str(torch.__version__),
            platform=platform.platform(),
            cpu_threads=torch.get_num_threads(),
            data_hashes={
                s: sha256((ROOT / "data" / f"{s}.jsonl").read_bytes()).hexdigest()
                for s in ["train", "validation", "test"]
            },
        )
        (MODEL_DIR / f"{args.kind}-results.json").write_text(
            json.dumps(result, indent=2)
        )
    else:
        if not args.line:
            parser.error("--line is required")
        m, v = load(args.kind)
        row = dict(
            before=[args.before], after=[args.after], line=args.line, style=STYLE[0]
        )
        s, l = infer(m, encode([row], v)[0])
        print(
            json.dumps(
                dict(
                    style=dict(zip(STYLE, s[0].tolist())),
                    intensity=dict(zip(LEVEL, l[0].tolist())),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
