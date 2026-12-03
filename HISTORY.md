# Run the delivery interpreter

Give the model a passage and mark the words that will be spoken. It returns six delivery scores and two intensity scores. This experiment classifies text. It produces no audio.

## Try a saved model

From this folder, use Python with the packages in `requirements.txt`. The recorded runs used Python 3.9 and PyTorch 2.8 on an Apple Silicon Mac.

```sh
python3 interpreter.py predict bigru \
  --before "The neighbors have waited overnight for the rescue team." \
  --line "You came back." \
  --after "The child reaches for her father's hand."
```

Change `bigru` to `jev-like` to run the other model. The numbers are the model's scores for its allowed answers. They have not been calibrated against people.

## Reproduce the experiment

1. Run `python3 build_data.py` to rebuild the three labelled splits from the local source snapshot.
2. Run `python3 reserve.py` to rebuild the separate pool for human review.
3. Run `python3 interpreter.py train jev-like` and `python3 interpreter.py train bigru` to rebuild the primary checkpoints. Each command replaces its saved model and results. Add `--seed 2027` or `--seed 2028` to rebuild the corresponding repeat in `models/replicates/`.
4. Run `python3 verify.py` to check the original source hashes, split separation, paired lines, human reserve, and saved predictions.

Open [the dataset reference](DATA.md) for sources, labels and coverage. Read [the experiment results](RESULTS.md) before using a score to choose a model.

## Inspect a change within a sentence

Run `python3 serve.py` and open http://127.0.0.1:8765/. Each timeline model predicts style and intensity for each English word. The page groups neighboring words with matching predictions. Expand “Original whole-line scores” for the earlier classifier.

Rebuild both timeline checkpoints with `python3 timeline.py`. They start from the primary line checkpoints and train on the original training rows plus 24 synthetic sentences with two labeled spans each. Six separate sentences select the epoch. On eight held-out synthetic sentences, the GRU predicted both adjacent style labels at the specified change in one case. The Jev-like tagger did so in zero. The test checks exact locations and styles on a small synthetic set. The timeline is experimental.

## Test simultaneous emotions

The live timeline now uses the blend checkpoints in `models/blends/`. Each word gets six independent style scores. Zero, one, or several can pass the cutoff. Expand a phrase to read its mean scores. “No clear emotion” means all scores were below cutoff. Scores are uncalibrated. The older whole-line classifier remains available under its own heading.

Run `python3 blends.py` after training the original timeline checkpoints to rebuild this version. The new hand-specified synthetic readings are in `blends.tsv`. The legacy examples still supply only one positive style each and may omit real blends. Validation selects the checkpoint and threshold on separate scenes. The test averages word scores within each annotated span and compares the resulting set to its intended reading. Out of nine blended test spans, Jev-like matched the exact set on zero and the GRU on one. Out of four single-style or unmarked test spans, the models incorrectly reported blends on one and three respectively. Independent human judgments are still pending.

## Compare the expanded dataset run

Choose **Training version** in the local tester. The default loads 28-emotion timeline checkpoints. The previous six-emotion checkpoints remain available. Run `python3 expanded.py` to repeat the local fine-tune from the saved blend models. The comparison in `models/expanded/comparison.json` includes the data hashes and exact-match counts. On older annotated spans, it scores only the original six emotions. On newly authored spans, it scores all 28. The additional categories were unavailable to the previous models. Validation selects the epoch and cutoff. These are single-seed, synthetic-label comparisons.

## Try the context and delivery models

Select **Latest · 32 emotions + delivery**. Each phrase shows predicted emotions and one suggested manner of speaking. A manner is a best guess among the assessed tags. Text can support several reasonable readings.

Run `python3 improve.py` to reproduce training on the expanded dataset. It initializes from the 28-emotion checkpoints and uses 1,296 local training examples, a small hand-written cue vocabulary, and a ranking loss for same-line contrasting scenes. A separate output learns from positive delivery annotations. Validation selects an epoch and emotion cutoff for each architecture. The 200 human-reserve passages were excluded.

The [comparison](models/performance/results.json) evaluates mean word scores within 59 annotated spans from 39 held-out synthetic scenes. It checks only the labels assessed for each source. Emotion micro-F1 increased from 0.147 to 0.226 for Jev-like and from 0.181 to 0.264 for the GRU. On the 18 mixed spans the exact set was recovered once by each new model. Delivery matched an annotated manner on 2 of 12 spans for Jev-like and 1 of 12 for the GRU. The experiment changes the data, objective, and word features together. It does not isolate which change caused the gain.
