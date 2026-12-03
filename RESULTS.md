# A small GRU had a modest lead on delivery style

Both models trained from random initialization on the same 1,000 labelled examples. Neither ran on rented compute. Across three seeds, the bidirectional GRU matched the held-out style label on 32.9% of lines. Always choosing the most common training style, hostile, scored 29.2%.

| Measure | Jev-like classifier | Bidirectional GRU |
|---|---:|---:|
| Style accuracy with context, mean of 3 seeds | 27.1% | 32.9% |
| Style accuracy with the line alone, same trained models | 22.8% | 29.6% |
| Style accuracy by seed (2026, 2027, 2028) | 25.7%, 28.7%, 26.9% | 31.0%, 32.2%, 35.7% |
| Macro F1 for style, mean of 3 seeds | 0.174 | 0.240 |
| Both readings correct on 20 matched line pairs, by seed | 0, 0, 0 | 8, 0, 4 |
| Intensity accuracy on 54 labelled test rows, mean of 3 seeds | 64.2% | 61.1% |
| Trainable parameters | 240,184 | 246,648 |
| Saved primary checkpoint | 1.06 MB | 1.08 MB |

Macro F1 gives each style equal weight. The 20 synthetic test pairs come from just five independent scene families, each with four phrasings. The 131 literary test lines come from three plays. Only 14 of those lines had an intensity label. The GRU led on style in all three runs. Those runs reuse the same texts, so they give little evidence about performance on other writing.

## How the runs worked

The Jev-like model embeds words, applies a three-word convolution, and uses two learned pooling queries to read the shared passage. It answers the two fixed questions in parallel. This is a local experiment inspired by Jev's decision interface. It does not implement general questions or reproduce proprietary internals. The GRU reads the same words forward and backward and uses the same two output heads.

Both models see up to 48 tokens before the marked line, 64 in the line, and 48 after it. Input outside this window is discarded. Training uses AdamW, batches of 32, and an intensity loss only when a label exists. Validation macro F1 selects the epoch, with a six-epoch patience limit. Seed 2026 is the primary saved run. Seeds 2027 and 2028 repeat the same procedure. Removing context only during evaluation tests sensitivity to that input. A dedicated line-only training run would be a stronger baseline for deciding whether to build a context model.

The local arm64 Mac used two PyTorch CPU threads. The 95th-percentile forward pass for the primary models took about 0.10 ms and 1.08 ms respectively over 100 warm, single-example calls with tokenization excluded. These timings cover text classification only. Whole-machine CPU share, end-to-end audio, real-time speech and the low-end Windows target still require measurement. All runs used $0 in external compute or labelling fees.

## Quality checks and limits

The builder rejects recognized negations and conflicting emotion cues. A spot check of training cues caught “on tenderhooks” being mapped to warmth. We fixed the rule, rebuilt the dataset, retrained both models, and repeated training with two more seeds. An early exploratory result used the prior dataset. Only final dataset hashes appear in the result files. The test set has been examined in this iteration and should not serve as a blind final benchmark for future tuning.

Source evidence and model predictions are saved for every test example. The literature labels are approximations. Neither a phrase's author nor a panel of listeners reviewed the synthetic labels. No model has been validated for naturalness, emotional preference, or audible delivery. The next independent check is to have people label the reserved scenes before collecting thousands more synthetic lines.

## Files behind the numbers

- `data/audit.json` records per-split counts, source groups, and hashes.
- `models/*-results.json` records validation history, test metrics, latency, checkpoint size, and the input hashes.
- `models/*-predictions.jsonl` records per-line predictions.
- `models/replicates/` contains the repeat runs and their checkpoints.
- `data/human-reserve.jsonl` contains the 200 unlabelled excerpts for the independent review.
