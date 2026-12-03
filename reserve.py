"""Reserve independent prose for later blind human judgments."""

import json
from collections import defaultdict
import random
import re
import xml.etree.ElementTree as ET
from build_data import ROOT, H, content, line_key, save


def main():
    rng = random.Random(5412)
    used = {
        line_key(json.loads(l)["line"])
        for s in ["train", "validation", "test"]
        for l in (ROOT / "data" / f"{s}.jsonl").read_text().splitlines()
    }
    selected = []
    for m in sorted((ROOT / "reserve-sources").glob("*/manifest.json")):
        by_chapter = defaultdict(list)
        for f in sorted(m.parent.glob("chapter-*.xhtml")):
            ps = [content(p) for p in ET.parse(f).iter(H + "p")]
            for i in range(2, len(ps) - 2):
                quotes = re.findall("“([^“”]+)”", ps[i])
                if len(quotes) != 1 or not 3 <= len(quotes[0].split()) <= 32:
                    continue
                line = quotes[0]
                if line_key(line) in used or not re.search(r"[A-Za-z]", line):
                    continue
                before, after = ps[i].split("“" + line + "”")
                left = " ".join((ps[i - 2 : i] + [before])).split()[-100:]
                right = " ".join(([after] + ps[i + 1 : i + 3])).split()[:100]
                by_chapter[f.stem].append(
                    dict(
                        book=m.parent.name,
                        chapter=f.stem,
                        paragraph=i,
                        id=f"{m.parent.name}/{f.stem}/{i}",
                        before=" ".join(left),
                        line=line,
                        after=" ".join(right),
                    )
                )
        for items in by_chapter.values():
            rng.shuffle(items)
        n = 0
        positions = defaultdict(list)
        while n < 50:
            count = n
            for ch, items in by_chapter.items():
                while items:
                    r = items.pop()
                    k = line_key(r["line"])
                    if k in used or any(
                        abs(r["paragraph"] - j) < 6 for j in positions[ch]
                    ):
                        continue
                    selected.append(r)
                    positions[ch].append(r["paragraph"])
                    used.add(k)
                    n += 1
                    break
                if n == 50:
                    break
            assert n > count, "Too few disjoint passages"
    assert len(selected) == 200
    rng.shuffle(selected)
    save(ROOT / "data" / "human-reserve.jsonl", selected)


if __name__ == "__main__":
    main()
