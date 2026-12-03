# Voice model training

Paste English text into the local tester to compare the trained emotion readers. Each reader returns scores for its own phrase boundaries. These experiments evaluate the emotion expressed in text. They do not measure how a person actually spoke the words.

## Run locally

Install the packages in `requirements.txt` in a Python environment compatible with the pinned wheels. Run `python3 serve.py` from this directory and open [the local tester](http://127.0.0.1:18770/). The local checkpoints ship with this repository. The pretrained reader is optional.

To enable the pretrained reader and rerun the comparison with it, download its pinned weights.

```sh
curl -fL "https://huggingface.co/SamLowe/roberta-base-go_emotions-onnx/resolve/$(cat models/goemotions/revision.txt)/onnx/model_quantized.onnx" -o models/goemotions/model_quantized.onnx
```

## What the benchmark shows

V4 trained from scratch on 39,108 rows. Its four training runs used successively richer data. The final selection compared candidates with explicit dislike supervision on 4,963 development comments. Open **Inspect the held-out benchmark and model errors** in the tester to see each prediction, the reference labels, and failures by emotion.

| Reader | Precision | Recall | Micro-F1 | Exact label sets out of 2,116 | Authored checks out of 40 |
|---|---:|---:|---:|---:|---:|
| v2 | .536 | .445 | .486 | 917 | 16 |
| v3 | .334 | .501 | .401 | 755 | 18 |
| v4 | .448 | .590 | .509 | 789 | 18 |
| Pretrained reference | .595 | .523 | .556 | 1,029 | 18 |

The human-labeled comment test covers 27 shared emotions. Two raters must agree for a label to count. A comment prediction is the union of the predicted phrase labels. We excluded earlier evaluation slices, shared threads, and normalized duplicates when selecting the 2,116 comments. The authored challenge contains 37 passages and 40 checks across 18 families. Its rubrics are assistant-authored and independent human review is pending. Both sets are now spent for final model selection.

After the v4 evaluation, two further experiments changed only the dislike classifier. The first missed all 11 positives in a 34-comment test. The second used 112 assistant-labeled natural comments plus 1,273 auxiliary examples, with fivefold selection on the natural training comments. On 60 fresh literary excerpts it detected 3 of 24 positives and falsely flagged 2 of 36 negatives. The excerpts were selected for aversion-related vocabulary and labeled by the assistant. These figures measure transfer on that specific sample. The original v4 benchmark above predates those revisions.

## Reproduce the run

1. Run `python3 train_v4.py` to rebuild the training shards and four checkpoints. The held-out texts are used for exclusion only. Every threshold except the original dislike cutoff is selected on development data. The original dislike cutoff was fixed at 0.80.
2. Run `python3 evaluate_v4.py` with the optional pretrained weights installed to reproduce the locked comparison. Future training decisions need fresh final data.
3. Run `python3 train_dislike_v4.py` and `python3 stance_transfer_v4.py` for the two stance experiments. Run `python3 evaluate_stance_transfer.py` for the literary transfer test. The earlier `evaluate_dislike_v4.py` also needs the three original GoEmotions CSVs in `data/emotion-v2/raw/`. Their hashes are in the prepared data manifest.

The snapshot includes prepared GoEmotions comments, local annotations, REMAN-derived training cues, MASSIVE-derived requests, and checkpoint digests. Source details are in [the dataset notes](data/emotion-v2/README.md). The files in [the evaluation directory](evaluation/v4) contain test IDs, rubrics, and individual predictions. Earlier experiment notes are in [the original README](HISTORY.md).
