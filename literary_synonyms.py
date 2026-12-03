"""Expand annotated training cues using WordNet senses and agreement among labels."""
import re
from collections import Counter, defaultdict

from literary_segments import examples
from train_literary_wordnet import wordnet


def cue_paraphrases(train):
    votes = defaultdict(Counter)
    for _, cue, label, *_ in examples(train):
        query = '_'.join(re.findall(r"[a-z]+",cue.casefold()))
        if not query:
            continue
        for rank, sense in enumerate(wordnet.synsets(query)[:3], 1):
            for lemma in sense.lemma_names():
                if lemma.lower()!=query:
                    votes[lemma.lower().replace('_',' ')][label] += 1/rank
    rows = []
    for phrase, counts in sorted(votes.items()):
        total = sum(counts.values())
        for label, weight in counts.items():
            rows.append((phrase,label,min(total,1.)*weight/total))
    return rows
