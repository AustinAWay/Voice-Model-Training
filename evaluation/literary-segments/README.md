# Literary emotion reader experiments

The target is 205 correct first choices across the historical 256 REMAN cue labels. Each reader ranks anger, disgust, fear, joy, sadness and surprise for a grammatical segment. Evaluation uses the segment with maximum overlap with the human cue. Different labels on the same segment can conflict. The maximum attainable with one choice per segment on these annotations is 239/256. Separate evaluation is needed for locating cues, judging neutral text and predicting spoken delivery.

## Training

The author-separated development fold contains 118 cue labels. Candidate fitting uses 542. After selection, refitting on the eligible training pool uses 661. The historical comparison has 213 passages. Eight consecutive matching words exclude a training passage when they also occur in the held-out pool. All historical comparisons here reuse that benchmark.

- The original GoEmotions segment reader matched 121/256.
- The classifier trained on literary phrases, character and word patterns, and our own GoEmotions scores matched 131/256. The twelve development configurations and confusion matrix are in results.json.
- The full-passage bidirectional GRU matched 121/256. We compared training with and without a second loss on the highlighted words. Development selected the eighth pass with that second loss. Every epoch is in gru.json.
- Adding 509 unique Potter and Andersen high-agreement sentences gave 141/256. All four annotations on each added sentence agree. The source combines anger and disgust, so we excluded that combined label. The additional sentences train four of the six labels. The REMAN test still measures all six. The development score tied the previous literary linear reader at 66/118. See tales.json.
- context-unreproduced.json records a failed transfer comparison. Predictions changed when quantized open readers processed different batches of text. The reported 166/256 from that run is invalid. Use single-item inference and independent checkpoint replay for the corrected experiment.

## Source and reproduction

Cecilia Ovesdotter Alm, *Affect in Text and Speech*, doctoral dissertation, University of Illinois at Urbana-Champaign, 2008. The author distributes the annotations under the GNU General Public License. The download script pins SHA-256 hashes. Grimm sentences are reserved for separate testing. A second small REMAN reserve contains only nine cues from six passages and is too small to establish 80% by itself.

[Alm's dataset and label definitions](https://people.rc.rit.edu/coagla/affectdata/)

Run from the repository root after preparing the existing GoEmotions and REMAN inputs.

```sh
/usr/bin/python3 literary_segments.py
/usr/bin/python3 train_literary_segments.py
/usr/bin/python3 train_literary_gru.py
/usr/bin/python3 train_literary_tales.py
/usr/bin/python3 train_literary_context.py
/usr/bin/python3 verify_literary_context.py
mkdir -p data/wordnet/raw/corpora
curl -fsSL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip -o data/wordnet/raw/corpora/wordnet.zip
/usr/bin/python3 train_literary_wordnet.py
```

## Follow-up results

The WordNet classifier reached 142/256. Adding 3,003 Potter and Andersen sentences with individual primary-emotion votes raised the score to **150/256 (58.6%)**. Each vote has weight proportional to the share of readers selecting it. A reader choosing neutral contributes no positive weight for the six emotions. Six settings explored the balance between the two sources. The selected setting reached 68/118 on development. Reproduce with `train_literary_tale_votes.py` and `compare_literary_pairs.py` after the WordNet download above. Checkpoints and the source archives have recorded hashes. The tables in tale-votes.json and paired.json retain the confusion matrix and paired results.

The corrected external-model comparison reached **158/256 (61.7%)**. It uses two frozen open neural readers plus our GoEmotions features. Development selected the segment alone. A separate process reloaded the checkpoint and reproduced the entire confusion matrix using scalar-product summation. See context.json and verify_literary_context.py. The from-scratch and transfer readers serve as offline experiments.
