# WordNet-Affect 1.1 training terms

Strapparava and Valitutti (2004), WordNet-Affect, CC BY 3.0. WordNet 1.6 is distributed under the accompanying Princeton license. The source mirror and original byte hashes are pinned in literary_affect.py and sources.json.

Run `python3 literary_affect.py` to rebuild terms.tsv. Each row pairs an English term with a six-emotion ancestor in the source hierarchy. Positive-fear and negative-fear map to fear. Ambiguous terms retain each applicable label. These dictionary labels are training examples, not passage judgments.

[Original project](https://wndomains.fbk.eu/wnaffect.html) · [Source mirror and license](https://github.com/leslie-huang/r-corpus/tree/1d09062e01c68be6d4dfbe5d62e4a09a6c5c069b/data/affect_wordnet)
