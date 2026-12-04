# Literary cue classification

Each model picks one of six emotions for the grammatical segment overlapping a human-marked cue. The benchmark contains 256 cue labels from 213 REMAN passages. It measures classification with known cue locations. The target is 205 correct (80%).

| Reader | Correct | Results |
|---|---:|---|
| Original GoEmotions reader | 121 | [Baseline](../go-votes/literature.json) |
| Literary phrase classifier | 131 | [Trials](results.json) |
| Full-passage bidirectional GRU | 121 | [Learning curves](gru.json) |
| 509 high-agreement fairy-tale sentences | 141 | [Trials](tales.json) |
| WordNet features | 142 | [Trials](wordnet.json) |
| WordNet and 3,003 sentences with individual votes | 150 | [Trials](tale-votes.json) · [Paired comparison](paired.json) |
| Classifier using two external pretrained readers | 158 | [Verified comparison](context.json) |

Training used 542 cue labels, development used 118 from separate authors, and final fitting used 661. Training excluded passages sharing eight consecutive words with held-out text. This benchmark has been evaluated repeatedly. The earlier transfer score of 166 failed independent replay when inference batch composition changed.

## Reproduce the locally trained reader

Prepare the [GoEmotions](../go-votes/README.md) and [REMAN](../../data/emotion-v2/README.md) inputs. From the repository root run:

```sh
mkdir -p data/wordnet/raw/corpora
curl -fsSL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip -o data/wordnet/raw/corpora/wordnet.zip
python3 train_literary_tale_votes.py
```

Story votes come from Potter and Andersen. Grimm is reserved for evaluation. Source: Cecilia Ovesdotter Alm, *Affect in Text and Speech* (2008). [Data, terms and label definitions](https://people.rc.rit.edu/coagla/affectdata/)

## December 4 development result

The research-only NRC reader ranked the human label first on 77/118 development segments. It scored 36/38 with familiar cue wording and 41/80 with unfamiliar wording. Across five held-out training-author folds it improved from 329/542 to 340/542, gaining in every fold. These checks measure emotion ranking on supplied segments. Shift detection and the two final accuracy targets remain unverified. [Checkpoint digest and development replay](nrc-replay.json) · [Fold counts](nrc-1-author-folds.json)
