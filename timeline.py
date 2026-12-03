"""Sequence-label the target words using the two locally trained encoders."""

import json
import random
import re

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from interpreter import ROOT, STYLE, LEVEL, Interpreter, tokens, read

WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+|[^\W_]+", re.UNICODE)
PATH = ROOT / "models" / "timeline"


class Tagger(Interpreter):
    def forward(self, x, region):
        keep = x.ne(0)
        emb = self.dropout(self.embedding(x) + self.region(region)) * keep.unsqueeze(-1)
        if self.kind == "jev-like":
            h = self.encoder(emb.transpose(1, 2)).transpose(1, 2).tanh()
        else:
            packed = pack_padded_sequence(
                emb, keep.sum(1).cpu(), batch_first=True, enforce_sorted=False
            )
            h = pad_packed_sequence(
                self.encoder(packed)[0], batch_first=True, total_length=x.shape[1]
            )[0]
        attention = self.questions(h).masked_fill(~keep.unsqueeze(-1), -1e8).softmax(1)
        ctx = torch.bmm(attention.transpose(1, 2), h)
        return self.style(h + ctx[:, 0:1]), self.level(h + ctx[:, 1:2])


def make(left, target, right, vocab):
    words = (
        ["<start>"]
        + left[-48:]
        + ["<line>"]
        + target
        + ["</line>"]
        + right[:48]
        + ["<end>"]
    )
    offset = min(len(left), 48) + 2
    ids = [vocab.get(w, 1) for w in words]
    reg = (
        [0] * (offset - 1)
        + [1] * (len(target) + 1)
        + [2] * (len(ids) - offset - len(target))
    )
    return ids, reg, offset


def annotations():
    groups = {}
    for raw in (ROOT / "changes.tsv").read_text().splitlines():
        if raw.startswith("#") or not raw:
            continue
        split, scene, *span = raw.split("|")
        spans = []
        for item in span:
            labels, text = item.split("/", 1)
            s, l = labels.split()
            spans.append((tokens(text), STYLE.index(s), LEVEL.index(l)))
        groups.setdefault(split, []).append((tokens(scene), spans, []))
    return groups


def examples(rowset):
    result = []
    for r in rowset:
        level = LEVEL.index(r["intensity"]) if r["intensity"] else -100
        result.append(
            (
                tokens(" ".join(r["before"])),
                [(tokens(r["line"])[:64], STYLE.index(r["style"]), level)],
                tokens(" ".join(r["after"])),
            )
        )
    return result


def batch(rows, v):
    inputs = []
    for left, spans, right in rows:
        target = [w for part, _, _ in spans for w in part]
        ids, reg, k = make(left, target, right, v)
        labels = [[-100] * len(ids) for _ in range(2)]
        for part, s, l in spans:
            for w in part:
                if WORD.fullmatch(w):
                    labels[0][k], labels[1][k] = s, l
                k += 1
        inputs.append((ids, reg, *labels))
    return [
        nn.utils.rnn.pad_sequence(
            [torch.tensor(r[i]) for r in inputs],
            batch_first=True,
            padding_value=0 if i < 2 else -100,
        )
        for i in range(4)
    ]


@torch.inference_mode()
def assess(model, rows, v):
    model.eval()
    x, g, y, z = batch(rows, v)
    scores = model(x, g)
    out = {}
    for key, logit, gold in zip(["style", "intensity"], scores, [y, z]):
        pred = logit.argmax(-1)
        mask = gold.ne(-100)
        out[key + "_word_accuracy"] = (pred[mask] == gold[mask]).float().mean().item()
        hits = changes = 0
        for i in range(len(rows)):
            t = gold[i, mask[i]]
            p = pred[i, mask[i]]
            if not len(t):
                continue
            edges = torch.where(t[1:] != t[:-1])[0]
            for e in edges.tolist():
                changes += 1
                hits += int(p[e] == t[e] and p[e + 1] == t[e + 1])
        out[key + "_exact_labeled_transitions"] = [hits, changes]
    return out


def train(kind):
    torch.manual_seed(439)
    rng = random.Random(439)
    source = torch.load(ROOT / "models" / f"{kind}.pt", weights_only=True)
    v = dict(source["vocab"])
    a = annotations()
    for left, spans, right in a["train"]:
        for w in left + [w for part, _, _ in spans for w in part] + right:
            if w not in v:
                v[w] = len(v)
    m = Tagger(len(v), kind)
    state = source["state"]
    with torch.no_grad():
        m.embedding.weight[: len(source["vocab"])].copy_(state.pop("embedding.weight"))
    m.load_state_dict(state, strict=False)
    rows = examples(read("train")) + a["train"] * 8
    opt = torch.optim.AdamW(m.parameters(), lr=0.0015)
    best = -1
    for epoch in range(1, 11):
        m.train()
        rng.shuffle(rows)
        for i in range(0, len(rows), 32):
            x, g, y, z = batch(rows[i : i + 32], v)
            s, l = m(x, g)
            loss = nn.functional.cross_entropy(s.transpose(1, 2), y)
            if z.ne(-100).any():
                loss += 0.35 * nn.functional.cross_entropy(l.transpose(1, 2), z)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2)
            opt.step()
        val = assess(m, a["validation"], v)["style_word_accuracy"]
        if val > best:
            best = val
            torch.save(
                dict(state=m.state_dict(), vocab=v, epoch=epoch), PATH / f"{kind}.pt"
            )
    model, v = load_tagger(kind)
    return assess(model, a["test"], v)


def load_tagger(kind):
    c = torch.load(PATH / f"{kind}.pt", map_location="cpu", weights_only=True)
    m = Tagger(len(c["vocab"]), kind)
    m.load_state_dict(c["state"])
    m.eval()
    return m, c["vocab"]


@torch.inference_mode()
def timeline(data, models):
    text = data["line"]
    matches = list(re.finditer(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+|[!?.,;:—]", text))
    parts = [m.group().lower().replace("’", "'") for m in matches]
    before = tokens(data["before"])
    after = tokens(data["after"])
    picked = [i for i, m in enumerate(matches) if WORD.fullmatch(m.group())]
    if not picked:
        return []
    words = [
        dict(
            text=text[
                0 if n == 0 else matches[i].start() : matches[picked[n + 1]].start()
                if n + 1 < len(picked)
                else len(text)
            ]
        )
        for n, i in enumerate(picked)
    ]
    for name, (model, v) in models.items():
        labels = getattr(model, "labels", STYLE)
        idx = 0
        for start in range(0, len(parts), 64):
            target = parts[start : start + 64]
            left = (
                parts[max(0, start - 48) : start]
                if start >= 48
                else before[-48:] + parts[:start]
            )
            tail = parts[start + 64 : start + 112]
            right = tail + after[:48] if len(tail) < 48 else tail
            ids, g, k = make(left, target, right, v)
            scores = model(torch.tensor([ids]), torch.tensor([g]))
            s = scores[0][0].sigmoid()
            l = scores[1][0].softmax(-1)
            while idx < len(picked) and picked[idx] < start + 64:
                pos = k + picked[idx] - start
                words[idx][name] = dict(
                    style=labels[s[pos].argmax()],
                    styles=[
                        label
                        for label, score in zip(labels, s[pos])
                        if score >= model.cutoff
                    ],
                    scores=dict(zip(labels, s[pos].tolist())),
                    intensity=LEVEL[l[pos].argmax()],
                )
                idx += 1
    return words


if __name__ == "__main__":
    PATH.mkdir(exist_ok=True)
    r = {k: train(k) for k in ["jev-like", "bigru"]}
    (PATH / "test.json").write_text(json.dumps(r, indent=2))
    print(r)
