"""Score anonymous exported listening forms against the reserved transcripts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from rapidfuzz.distance import Levenshtein
from pilot import transcript, words


def summarize(records, split, ballots):
    items = [[item] for item in split["test"]] + [split["paragraph"]]
    rows = defaultdict(list)
    for path in ballots:
        answers = json.loads(path.read_text())["answers"]
        if sorted(a["item"] for a in answers) != list(range(len(items))):
            raise ValueError(f"Incomplete or repeated items in {path.name}")
        for a in answers:
            ref = words(
                " ".join(transcript(records / (i + ".wav")) for i in items[a["item"]])
            )
            error = Levenshtein.distance(ref, words(a["transcript"]))
            rows[a["arm"]].append((error, len(ref), a["naturalness"], a["resemblance"]))
    for arm, values in sorted(rows.items()):
        errors, counts, naturalness, resemblance = zip(*values)
        print(
            arm,
            json.dumps(
                dict(
                    ratings=len(values),
                    word_errors=sum(errors),
                    reference_words=sum(counts),
                    naturalness=mean(naturalness),
                    resemblance=mean(resemblance),
                )
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("ballots", type=Path, nargs="+")
    args = parser.parse_args()
    summarize(args.records, json.loads(args.split.read_text()), args.ballots)
