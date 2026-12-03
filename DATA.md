# Delivery dataset reference

For the 32-label phrase-level dataset with 15 delivery tags, see [data/expanded/README.md](data/expanded/README.md). The counts below describe the original six-label dataset.

An example contains a marked line, nearby dialogue, and a proposed performance. All examples are in English.

| File | Rows | Purpose |
|---|---:|---|
| data/train.jsonl | 1,000 | Update model weights |
| data/validation.jsonl | 132 | Select the checkpoint |
| data/test.jsonl | 171 | Compare performance on held-out works and scene families |
| data/human-reserve.jsonl | 200 | Collect independent judgments later. No ratings yet. |

## Where the labels come from

**600 training examples use real dialogue with synthetic labels.** The source archive contains 22 plays by George Bernard Shaw, Henrik Ibsen, and Oscar Wilde. The builder maps a character's leading stage direction to one of six delivery styles. It keeps the exact cue and the source row for inspection. It drops cues with multiple recognized styles or recognized negation. It hides the cue from the predictor. In this process, “laughing” can become “amused” even when an actor might choose a bitter laugh. A missing intensity stays blank and contributes no intensity training loss.

**400 training examples are original synthetic contrasts.** Each of 50 scene families has two intended deliveries and four versions of a common line. Both sides of a pair use exactly the same line. These 400 rows contain 100 distinct scene contexts. Treat the paraphrases as related observations. The test set includes five other synthetic families and three held-out plays. Keep all variations of a family and all excerpts of a play in one split. No normalized target line repeats across the three labelled splits.

A source example may offer more than one reasonable reading. Synthetic labels represent the author's intended performance or the rule's interpretation of a stage direction. They do not establish human preference. The English period plays, selected because they include performance cues, overrepresent explicit emotions and Shaw's dialogue. The modern synthetic scenes are deliberately compact. Neutral, sarcastic, and mixed deliveries are outside the model's six available choices.

## Fields

| Field | Meaning |
|---|---|
| before, line, after | Model input. Earlier context, marked phrase, and later context. |
| style | One of amused, anxious, hostile, sad, surprised, and warm. |
| intensity | Mild, strong, or missing. Intensity describes strength of delivery rather than volume. |
| source_file, row, evidence | Audit information. For plays, row is the zero-based table-row index in the source XHTML. |
| id, book, kind, speaker | Provenance. For a synthetic example, book identifies its scene family. |

The phrase “You kept it” appears in two training scenes. In one, a grandfather has saved his granddaughter's handmade locket. In the other, an investigator has kept the missing evidence. The intended readings are warm and hostile. Both sides have the same punctuation.

## Sources and permissions

Each play lives in `sources/<repository>/`. Its manifest records the Standard Ebooks repository, revision, and SHA-256 hashes. The archived `uncopyright.xhtml` and `LICENSE.md` give the edition's terms. Standard Ebooks states that the original writing is believed to be in the US public domain and dedicates its editorial contributions to the public domain. Each release retains its original notices. All sources used to rebuild the rows are included locally.

The separate human reserve uses 50 passages each from *Jane Eyre*, *Great Expectations*, *Persuasion*, and *Pride and Prejudice*. Each record includes the book, chapter, paragraph, nearby text, and exact marked words. No reserve book enters training or checkpoint selection. The 200 excerpts come from four books and may include related characters and events. Ask three readers per excerpt and allow neutral, mixed, other, or unclear before treating this as a benchmark.

## Research reading

- [MELD](references/P19-1050.pdf) describes emotion labels on dialogue in context. We used the paper as background. Its television scripts are excluded from the data. [Publisher](https://aclanthology.org/P19-1050/)
- [Synthetic data for classification](references/2023.emnlp-main.647.pdf) reports difficulties on subjective tasks. This motivates keeping the independently judged reserve. [Publisher](https://aclanthology.org/2023.emnlp-main.647/)
- [TypeSafe's Jev introduction](https://docs.typesafe.ai/introduction) describes typed answers evaluated against shared input. The local implementation borrows that behavior for two fixed questions. TypeSafe supplied no code, weights, predictions, or training examples.
