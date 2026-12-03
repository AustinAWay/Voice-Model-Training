"""Build multi-label delivery examples without changing the six-style training files."""
from collections import Counter
import json

from build_data import ROOT, STYLES, line_key, plays, save

OUT = ROOT / "data" / "expanded"
SPLITS = ("train", "validation", "test")
# Use whole directions. "Laughing bitterly" and "trying to look grateful"
# cannot be safely assigned from the individual words.
CUES = {
    "awe": "with awe|in awe|awed",
    "boredom": "bored|with boredom",
    "loneliness": "with loneliness",
    "jealousy": "jealously|with jealousy",
    "admiration": "admiringly|with admiration|in admiration",
    "anger": "angrily|furious|furiously|in a rage|outraged|indignantly",
    "annoyance": "annoyed|irritably|impatiently|exasperated|out of patience|vexed",
    "acceptance": "resignedly|with resignation",
    "compassion": "sympathetically|compassionately|with compassion",
    "contempt": "contemptuously|scornfully|with contempt|with scorn",
    "confusion": "puzzled|bewildered|perplexed|in perplexity",
    "curiosity": "with curiosity|inquisitively|curious",
    "disappointment": "disappointed|with disappointment",
    "disgust": "disgusted|with disgust|revolted|in disgust",
    "embarrassment": "embarrassed|with embarrassment|in embarrassment",
    "envy": "enviously|with envy",
    "excitement": "excitedly|with excitement",
    "fear": "terrified|in terror|in fear|frightened",
    "gratitude": "gratefully|with gratitude",
    "hope": "hopefully|with hope",
    "joy": "delighted|joyfully|with delight|in delight|with joy",
    "longing": "longingly|with longing",
    "pride": "proudly|with pride",
    "relief": "with relief|relieved|in relief",
    "remorse": "remorsefully|with remorse",
    "suspicion": "suspiciously|with suspicion",
}
BY_CUE = {cue: label for label, cues in CUES.items() for cue in cues.split("|")}
LABELS = sorted(set(CUES) | set(STYLES))


# These are intended readings. No acoustic measurements were taken.
DELIVERY = {
    "whispered": "whispering|in a whisper|in whispers",
    "shouted": "shouting|shouts|yelling|at the top of his voice|at the top of her voice",
    "quiet": "softly|quietly|in a low voice|in low tones",
    "fast": "rapidly|speaking rapidly",
    "slow": "slowly|speaking slowly",
    "halting": "haltingly|faltering|stammering|stammering out",
    "hesitant": "hesitantly|hesitatingly",
    "breathless": "breathlessly|breathless",
    "clipped": "in clipped tones",
    "flat": "in a monotone|tonelessly",
    "formal": "formally|with formality",
    "sarcastic": "sarcastic|sarcastically|with sarcasm",
    "playful": "playfully|in a playful tone",
    "reassuring": "reassuringly|in a reassuring tone",
    "deadpan": "deadpan",
}
BY_DELIVERY = {cue: tag for tag, cues in DELIVERY.items() for cue in cues.split("|")}


def span(start, text, labels, intensity):
    assert set(labels) <= set(LABELS)
    return dict(start=start, end=start + len(text), text=text, emotions=labels,
                intensity=intensity, delivery=None)


def whole_line(row, source):
    row = row.copy()
    label = row.pop("style")
    row["annotation_source"] = source
    row["spans"] = [span(0, row["line"], [label], row.pop("intensity"))]
    return row


def authored(filename, has_level):
    for i, raw in enumerate(filename.read_text().splitlines(), 1):
        if not raw or raw.startswith("#"):
            continue
        split, context, *pieces = raw.split("|")
        line = ""
        spans = []
        for piece in pieces:
            descriptor, words = piece.split("/", 1)
            descriptor, _, tags = descriptor.partition(";")
            labels, level = descriptor.split() if has_level else (descriptor, None)
            if line:
                line += " "
            spans.append(span(len(line), words, [] if labels == "none" else labels.split("+"), level))
            if tags:
                spans[-1]["delivery"] = tags.split("+")
                assert set(spans[-1]["delivery"]) <= DELIVERY.keys()
            line += words
        yield split, dict(id=f"{filename.stem}/{i}", before=[context], line=line,
                          after=[], spans=spans, annotation_source="authored_spans")


def main():
    rows = {}
    book_splits = {}
    ids = {}
    occupied = {}
    for split in SPLITS:
        rows[split] = []
        path = ROOT / "data" / f"{split}.jsonl"
        for raw in path.read_text().splitlines():
            row = json.loads(raw)
            literary = row["kind"] == "literary"
            if literary:
                book_splits[row["book"]] = split
            new = whole_line(row, "legacy_stage_direction" if literary else "authored_line")
            ids[new["id"]] = (split, len(rows[split]))
            occupied[line_key(new["line"])] = split
            rows[split].append(new)

    def detailed_cue(cue):
        return BY_CUE.get(cue.casefold().strip(" .!"))

    for row in plays(detailed_cue):
        split = book_splits[row["book"]]
        key = line_key(row["line"])
        new = whole_line(row, "exact_stage_direction")
        if new["id"] in ids:
            _, i = ids[new["id"]]
            rows[split][i] = new
        elif key and key not in occupied:
            occupied[key] = split
            rows[split].append(new)

    # A voice direction alone supplies no emotion judgment.
    for row in plays(lambda cue: BY_DELIVERY.get(cue.casefold().strip(" .!"))):
        split = book_splits[row["book"]]
        key = line_key(row["line"])
        if row["id"] in ids:
            _, i = ids[row["id"]]
            new = rows[split][i]
            tag = row["style"]
        elif key and key not in occupied:
            occupied[key] = split
            tag = row.pop("style")
            new = row
            new["spans"] = [span(0, row["line"], [], row.pop("intensity"))]
            new["spans"][0]["emotions"] = None
            new["annotation_source"] = "stage_delivery_only"
            rows[split].append(new)
        else:
            continue
        new["spans"][0]["delivery"] = [tag]

    for name, has_level in [(ROOT / "changes.tsv", True), (ROOT / "blends.tsv", True),
                            (OUT / "scenes.tsv", False), (OUT / "performance.tsv", False)]:
        for split, row in authored(name, has_level):
            rows[split].append(row)

    audit = {}
    seen_lines = {}
    seen_ids = set()
    for split, group in rows.items():
        counts = Counter()
        sources = Counter()
        delivery = Counter()
        annotated = 0
        mixed = shifts = neutral = 0
        for row in group:
            assert row['id'] not in seen_ids
            seen_ids.add(row['id'])
            key = line_key(row["line"])
            assert seen_lines.setdefault(key, split) == split, row["id"]
            labels = []
            annotated += any(s["delivery"] for s in row["spans"])
            for s in row["spans"]:
                assert row["line"][s["start"]:s["end"]] == s["text"]
                delivery.update(s["delivery"] or [])
                if s["emotions"] is None:
                    continue
                labels.append(frozenset(s["emotions"]))
                counts.update(s["emotions"])
                neutral += not s["emotions"]
            mixed += any(len(s) > 1 for s in labels)
            shifts += any(a != b for a, b in zip(labels, labels[1:]))
            sources[row["annotation_source"]] += 1
        assert set(counts) == set(LABELS), set(LABELS) - set(counts)
        assert set(delivery) == set(DELIVERY), set(DELIVERY) - set(delivery)
        audit[split] = dict(delivery_rows=annotated, delivery_span_counts=dict(sorted(delivery.items())), rows=len(group), mixed_rows=mixed, shift_rows=shifts,
                            neutral_spans=neutral, source_counts=sources, span_counts=dict(sorted(counts.items())))
    for split in SPLITS:
        save(OUT / f"{split}.jsonl", rows[split])
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print({k: {f: v[f] for f in ("rows","mixed_rows","shift_rows")} for k,v in audit.items()})


if __name__ == "__main__":
    main()
