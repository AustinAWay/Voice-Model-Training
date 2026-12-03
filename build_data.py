"""Build delivery examples from dialogue and withheld literary stage directions."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import random
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
H = "{http://www.w3.org/1999/xhtml}"
TYPE = "{http://www.idpf.org/2007/ops}type"
STYLES = {
    "hostile": r"angr|indignan|irritat|furious|fury|enrag|savag|wrath|resent|impatien|crossly|annoy|exasperat|fierce|threaten|menac|snarl|reproach|scorn|contempt",
    "anxious": r"anxi|alarm|afraid|fright|terror|terrifi|nervous|panic|apprehens|unnerv|tenderhooks|tenterhooks|timid|uneas|aghast|horror|horrifi|dismay|tremul|desperat",
    "amused": r"amus|laugh|giggl|chuckl|mirth|jocular|playful|merril|teasing",
    "surprised": r"surpris|astonish|amaze|startl|astound|taken aback|bewilder|incredul|dumbfound",
    "warm": r"tender(?:ly|ness)?\b|affection|loving|kindly|fondly|sympathe|grateful|encouraging|soothing|reassur|cordial|compassion",
    "sad": r"sobb|weeping|in tears|tearful|sorrow|sadly|mourn|melanchol|brokenhearted|disconsol|deject|despond|distress|plaintive",
}
# Intensity is labelled only when the writer supplies an explicit cue.
STRONG = r"furious|fury|enrag|terror|terrifi|panic|frantic|vehement|violent|passionat|in agony|hysteric|screaming|shrieking|burst(s|ing)? into (tears|laughter)"
MILD = r"slightly|a little|somewhat|faintly|mildly|gently|rather|a shade"


def clean(text):
    return " ".join(text.replace("\u2060", "").replace("\xad", "").split())


def content(node):
    return clean("".join(node.itertext()))


def save(path, rows):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


def classify(cue):
    if re.search(
        r"\b(?:despairing wrath|not|without|no longer|pretend\w*|feign\w*|conceal\w*|suppress\w*|restrain\w*)\b",
        cue,
        re.I,
    ):
        return None
    hits = [k for k, v in STYLES.items() if re.search(r"\b(?:" + v + ")", cue, re.I)]
    return hits[0] if len(hits) == 1 else None


def plays(classifier=classify):
    for manifest in sorted((ROOT / "sources").glob("*/manifest.json")):
        for f in sorted(manifest.parent.glob("*.xhtml")):
            turns = []
            for idx, tr in enumerate(ET.parse(f).iter(H + "tr")):
                cells = tr.findall(H + "td")
                if len(cells) != 2 or "persona" not in cells[0].get(TYPE, ""):
                    continue
                name = content(cells[0])
                cell = cells[1]
                # Only a direction before the first spoken word can label the opening phrase.
                words = cell.text or ""
                cue = ""
                for child in cell:
                    if "stage-direction" in child.get(TYPE, ""):
                        if not words.strip():
                            cue += " " + content(child)
                        elif words.strip():
                            break
                    else:
                        words += "".join(child.itertext())
                    words += child.tail or ""
                words = clean(words)
                if words:
                    turns.append((idx, name, words, cue.strip()))
            for j, (idx, name, line, cue) in enumerate(turns):
                if not 2 <= len(line.split()) <= 85:
                    continue
                style = classifier(cue)
                if not style:
                    continue
                past = turns[max(0, j - 2) : j]
                future = turns[j + 1 : j + 3]
                if not (past or future):
                    continue

                def segment(items):
                    return [n + ": " + " ".join(w.split()[:55]) for _, n, w, _ in items]

                hi = bool(re.search(STRONG, cue, re.I))
                lo = bool(re.search(MILD, cue, re.I))
                yield dict(
                    id=f"{manifest.parent.name}/{f.stem}/{idx}",
                    book=manifest.parent.name,
                    kind="literary",
                    speaker=name,
                    before=segment(past),
                    line=line,
                    after=segment(future),
                    style=style,
                    intensity=("strong" if hi else "mild") if hi != lo else None,
                    evidence=cue,
                    source_file=str(f.relative_to(ROOT)),
                    row=idx,
                )


def synthetic():
    for raw in (ROOT / "scenes.tsv").read_text().splitlines():
        if raw.startswith("#") or not raw:
            continue
        family, lines, a, left, b, right = raw.split("|")
        for idx, line in enumerate(lines.split("/")):
            for side, (labels, context) in enumerate([(a, left), (b, right)]):
                style, intensity = labels.split(",")
                yield dict(
                    id=f"pair/{family}/{idx}/{side}",
                    book=family,
                    kind="paired",
                    speaker="Speaker",
                    before=[context],
                    line=line,
                    after=[],
                    style=style,
                    intensity=intensity,
                    evidence="Intended reading specified by synthetic scene author",
                    source_file="scenes.tsv",
                    row=family,
                )


def line_key(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    rng = random.Random(723)
    pairs = list(synthetic())
    val_families = {"ribbon", "address", "postcard", "bench", "mask"}
    test_families = {"shelf", "sleeve", "toast", "rope", "marble"}
    val_books = {
        "george-bernard-shaw_heartbreak-house",
        "henrik-ibsen_ghosts_william-archer",
        "oscar-wilde_lady-windermeres-fan",
    }
    test_books = {
        "george-bernard-shaw_arms-and-the-man",
        "henrik-ibsen_hedda-gabler_edmund-gosse_william-archer",
        "oscar-wilde_an-ideal-husband",
    }
    data = {k: [] for k in ["train", "validation", "test"]}
    for r in pairs:
        split = (
            "test"
            if r["book"] in test_families
            else "validation"
            if r["book"] in val_families
            else "train"
        )
        data[split].append(r)
    seen = {line_key(r["line"]) for r in pairs}
    plays_by_split = defaultdict(list)
    for r in plays():
        split = (
            "test"
            if r["book"] in test_books
            else "validation"
            if r["book"] in val_books
            else "train"
        )
        plays_by_split[split].append(r)
    for split in ["test", "validation", "train"]:
        pool = plays_by_split[split]
        rng.shuffle(pool)
        for r in pool:
            key = line_key(r["line"])
            if key in seen:
                continue
            seen.add(key)
            data[split].append(r)
            if split == "train" and len(data[split]) == 1000:
                break
    assert len(data["train"]) == 1000
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    for split, rows in data.items():
        rng.shuffle(rows)
        save(folder / (split + ".jsonl"), rows)
        assert len({r["id"] for r in rows}) == len(rows)
        assert all(
            r["style"] in STYLES and r["line"] and r["before"] + r["after"]
            for r in rows
        )
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        for key, fn in [("book", str), ("line", line_key)]:
            assert not ({fn(r[key]) for r in data[a]} & {fn(r[key]) for r in data[b]})
    summary = {
        split: dict(
            rows=len(rows),
            kinds=dict(Counter(r["kind"] for r in rows)),
            styles=dict(Counter(r["style"] for r in rows)),
            intensities=dict(Counter(r["intensity"] or "unlabelled" for r in rows)),
            groups=sorted({r["book"] for r in rows}),
            sha256=sha256((folder / (split + ".jsonl")).read_bytes()).hexdigest(),
        )
        for split, rows in data.items()
    }
    (folder / "audit.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print({k: v["kinds"] for k, v in main().items()})
