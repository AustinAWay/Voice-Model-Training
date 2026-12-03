"""Train and compare local context-aware performance taggers."""

import json
import random
import re
from collections import defaultdict
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F
from nltk.stem import SnowballStemmer
from interpreter import ROOT, STYLE, LEVEL, tokens
from timeline import Tagger, make, WORD
from expanded import DATA, records, load_expanded

OUT = ROOT / "models/performance"
audit = json.loads((DATA / "audit.json").read_text())
EM = STYLE + sorted(set(audit["train"]["span_counts"]) - set(STYLE))
DEL = sorted(audit["train"]["delivery_span_counts"])
ALL = EM + DEL
OLD = STYLE + sorted(
    set(EM) - set(STYLE) - {"awe", "boredom", "jealousy", "loneliness"}
)


def lexicon():
    stem = SnowballStemmer("english").stem
    cues = defaultdict(set)
    words = set()
    for row in (ROOT / "cue_words.tsv").read_text().splitlines():
        if row.startswith("#"):
            continue
        tag, text = row.split("\t")
        for w in text.split():
            cues[stem(w)].add(ALL.index(tag))
            words.add(w)
    return stem, cues, words


class Model(Tagger):
    def __init__(self, v, kind):
        super().__init__(len(v), kind)
        self.style = nn.Linear(64, len(ALL))
        self.labels = EM
        self.delivery_labels = DEL
        self.register_buffer("cues", torch.zeros(len(v), len(ALL)))
        self.gain = nn.Parameter(torch.full((len(ALL),), 1.0))

    def forward(self, x, g):
        raw, level = super().forward(x, g)
        cues = self.cues[x]
        # A nearby word can guide a span. A more distant scene cue gives weaker evidence.
        local = F.max_pool1d(cues.transpose(1, 2), 7, stride=1, padding=3).transpose(
            1, 2
        )
        scene = cues.amax(1, keepdim=True)
        raw = raw + self.gain * (2 * local + scene)
        if raw.size(-1) == len(EM):
            return raw, level
        return raw[:, :, : len(EM)], level, raw[:, :, len(EM) :]


def load_new(kind, emotion_only=False):
    cp = torch.load(OUT / f"{kind}.pt", weights_only=True)
    assert cp["labels"] == EM and cp["delivery"] == DEL
    m = Model(cp["vocab"], kind)
    m.load_state_dict(cp["state"])
    if emotion_only:
        head = nn.Linear(m.style.in_features, len(EM))
        head.load_state_dict({k: v[:len(EM)] for k, v in m.style.state_dict().items()})
        m.style = head
        m.cues = m.cues[:, :len(EM)].contiguous()
        m.gain = nn.Parameter(m.gain[:len(EM)].detach().clone())
    m.cutoff = cp["cutoff"]
    m.eval()
    return m, cp["vocab"]


def prepare(row, v):
    left = tokens(" ".join(row["before"]))
    right = tokens(" ".join(row["after"]))
    parts = [tokens(s["text"]) for s in row["spans"]]
    x, g, k = make(left, [w for part in parts for w in part], right, v)
    y = torch.full((len(x), len(EM)), -1.0)
    d = torch.zeros(len(x), len(DEL))
    z = torch.full((len(x),), -100)
    spans = []
    for s, part in zip(row["spans"], parts):
        ix = [k + j for j, w in enumerate(part) if WORD.fullmatch(w)]
        k += len(part)
        if not ix:
            continue
        known = s["emotions"]
        if known is not None:
            if row["id"].startswith("performance/"):
                y[ix] = 0
            elif row["id"].startswith("scenes/"):
                for a in OLD:
                    y[ix, EM.index(a)] = 0
            elif row["annotation_source"] != "exact_stage_direction":
                y[ix, : len(STYLE)] = 0
            for a in known:
                y[ix, EM.index(a)] = 1
        for a in s.get("delivery") or []:
            d[ix, DEL.index(a)] = 1
        if s["intensity"]:
            z[ix] = LEVEL.index(s["intensity"])
        spans.append((ix, s))
    return (torch.tensor(x), torch.tensor(g), y, d, z), spans


def batch(items):
    return [
        nn.utils.rnn.pad_sequence(f, batch_first=True, padding_value=p)
        for f, p in zip(zip(*items), (0, 0, -1, 0, -100))
    ]


@torch.inference_mode()
def score(m, v, rows, labels):
    m.eval()
    saved = []
    for row in rows:
        features, spans = prepare(row, v)
        outputs = m(*[a[None] for a in features[:2]])
        for ix, s in spans:
            if s["emotions"] is None:
                continue
            raw = outputs[0][0, ix].sigmoid().mean(0)
            delivery = (
                DEL[outputs[2][0, ix].mean(0).argmax()] if len(outputs) > 2 else None
            )
            saved.append((row["id"], s, dict(zip(labels, raw.tolist())), delivery))
    return saved


def metrics(scores, cut):
    groups = defaultdict(
        lambda: dict(
            n=0,
            tp=0,
            fp=0,
            miss=0,
            exact=0,
            blends=0,
            blend_hits=0,
            manner_trials=0,
            manner_hits=0,
        )
    )
    for rid, s, p, d in scores:
        group = rid.split("/")[0]
        allowed = EM if group == "performance" else OLD if group == "scenes" else STYLE
        gold = set(s["emotions"])
        pred = {a for a in allowed if p.get(a, 0) >= cut}
        for g in [groups["all"], groups[group]]:
            g["n"] += 1
            g["exact"] += gold == pred
            g["tp"] += len(gold & pred)
            g["fp"] += len(pred - gold)
            g["miss"] += len(gold - pred)
            if len(gold) > 1:
                g["blends"] += 1
                g["blend_hits"] += gold == pred
            if s["delivery"] and d is not None:
                g["manner_trials"] += 1
                g["manner_hits"] += d in s["delivery"]
    for g in groups.values():
        g["f1"] = 2 * g["tp"] / max(1, 2 * g["tp"] + g["fp"] + g["miss"])
    return dict(groups)


def fit(kind, tr, dev):
    torch.manual_seed(489)
    rng = random.Random(489)
    base, v0 = load_expanded(kind)
    v = v0.copy()
    stem, cues, cue_words = lexicon()
    for w in sorted(
        cue_words
        | {
            w
            for r in tr
            for t in [*r["before"], r["line"], *r["after"]]
            for w in tokens(t)
        }
    ):
        if w not in v:
            v[w] = len(v)
    m = Model(v, kind)
    state = base.state_dict()
    with torch.no_grad():
        m.embedding.weight[: len(v0)].copy_(state.pop("embedding.weight"))
        sw = state.pop("style.weight")
        sb = state.pop("style.bias")
        m.style.bias.fill_(-2.3)
        for i, label in enumerate(base.labels):
            j = EM.index(label)
            m.style.weight[j].copy_(sw[i])
            m.style.bias[j] = sb[i]
        for w, i in v.items():
            for j in cues[stem(w)]:
                m.cues[i, j] = 1
    m.load_state_dict(state, strict=False)
    features = [prepare(row, v)[0] for row in tr]
    pairs = defaultdict(list)
    units = []
    for i, r in enumerate(tr):
        if r["id"].startswith("pair/"):
            pairs[r["id"].rsplit("/", 1)[0]].append(i)
        else:
            units.extend(
                [[i]] * (5 if r["annotation_source"] == "authored_spans" else 1)
            )
    units.extend(pairs.values())
    opt = torch.optim.AdamW(m.parameters(), lr=0.00065)
    best = -1
    for epoch in range(9):
        rng.shuffle(units)
        m.train()
        for pos in range(0, len(units), 24):
            group = units[pos : pos + 24]
            idx = [i for unit in group for i in unit]
            x, g, y, d, z = batch([features[i] for i in idx])
            s, l, h = m(x, g)
            mask = y >= 0
            loss = s.sum() * 0
            if mask.any():
                loss += F.binary_cross_entropy_with_logits(s[mask], y[mask])
            if z.ne(-100).any():
                loss += 0.15 * F.cross_entropy(l.transpose(1, 2), z)
            if d.sum():
                loss -= 0.4 * (h.log_softmax(-1) * d).sum() / d.sum()
            cursor = 0
            rank = []
            for unit in group:
                if len(unit) == 2:
                    a, b = cursor, cursor + 1
                    sa, sb = [s[k][y[k].ge(0).any(-1)].mean(0) for k in [a, b]]
                    la, lb = [EM.index(tr[i]["spans"][0]["emotions"][0]) for i in unit]
                    if la != lb:
                        rank.extend(
                            [
                                F.softplus(0.6 - sa[la] + sb[la]),
                                F.softplus(0.6 - sb[lb] + sa[lb]),
                            ]
                        )
                cursor += len(unit)
            if rank:
                loss += 0.25 * torch.stack(rank).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2)
            opt.step()
        scored = score(m, v, dev, EM)
        for cut in [0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.6]:
            val = metrics(scored, cut)
            objective = (
                sum(
                    val[k]["f1"] for k in ["changes", "blends", "scenes", "performance"]
                )
                / 4
            )
            if objective > best:
                best = objective
                torch.save(
                    dict(
                        vocab=v,
                        state=m.state_dict(),
                        labels=EM,
                        delivery=DEL,
                        cutoff=cut,
                        epoch=epoch + 1,
                    ),
                    OUT / f"{kind}.pt",
                )
    print("finished", kind, "validation", best, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tr = records("train")
    dev, test = [
        [r for r in records(s) if r["annotation_source"] == "authored_spans"]
        for s in ["validation", "test"]
    ]
    assert not {r["line"].casefold().strip() for r in tr} & {
        r["line"].casefold().strip() for r in test
    }
    for kind in ["jev-like", "bigru"]:
        fit(kind, tr, dev)
    result = {}
    for kind in ["jev-like", "bigru"]:
        result[kind] = {}
        for name, loader in [("previous", load_expanded), ("new", load_new)]:
            m, v = loader(kind)
            result[kind][name] = metrics(score(m, v, test, m.labels), m.cutoff)
    result["dataset"] = {
        s: sha256((DATA / f"{s}.jsonl").read_bytes()).hexdigest()
        for s in ["train", "validation", "test"]
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    for k in ["jev-like", "bigru"]:
        print(k, {v: d["all"] for v, d in result[k].items()}, flush=True)
