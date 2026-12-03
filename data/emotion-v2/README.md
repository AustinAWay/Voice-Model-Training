# Emotion corpus v2

The training target is the feeling a speaker expresses over a particular range of words, given the surrounding passage. This release adds individual rater votes, human cue-to-character annotations, real assistant requests and controlled context changes. The three labeled tasks have different meanings. Feed each to its corresponding training objective.

| Files in prepared/ | Unit | Training use |
|---|---|---|
| comments-train, dev, test (.jsonl) | Whole Reddit comment | Predict soft label targets from individual human votes. A score of two thirds means two out of three valid readers selected that label. Never broadcast a comment score to each word. |
| roles-train, validation (.jsonl) | Literary cue linked to a character | Learn to locate who experiences a feeling. Each relation carries the cue, character and source modifier. A negated cue is an attribution example with negation. This layer makes no claim about the narrator's emotional reading. |
| spans-train, validation (.jsonl) | Spoken target and character ranges | Input before, line, after and speaker. Predict emotion labels on the target line. Offsets are zero-based, end exclusive Unicode character indices. Source distinguishes an authored example, literary proxy, or assistant review from an independent human vote. |
| request-annotation-pool.jsonl | Assistant request, intent and scenario | Collection only. Intent labels do not decide emotion. |
| benchmark-blind.jsonl | 200 protected v1 passages | For eventual human evaluation. No gold emotion ratings are available. |

## Reading the labels

Use targets.py to produce a target vector and the companion loss mask in your model's label order. For span targets, positives are 1, explicitly assessed absences are 0, and all other dimensions have their loss masked. An authored neutral supervises absence across this inventory, while unclear has zero assessed labels. Comments score only the GoEmotions inventory. Keep task losses normalized separately. Raw emotions in REMAN include source-specific trust and anticipation. Preserve them in the role task; any future merge into the spoken vocabulary requires a stated mapping. model_score in the review key selects interesting requests and never supplies a training label.

The new authored contrast examples contain 16 distinct target lines, each in three independently written contexts. Four triplets are held out for development. Each emotional context includes explicitly reviewed absent labels in checked-absences.tsv. The multi-clause set adds 12 scenes with three marked ranges each. These are plausible authored readings; they require independent review. A coverage audit also led to 24 targeted training examples across eight thin labels, each with an exact phrase and a checked absence. The following clause remains unassessed. Old source-specific positives remain partial, broad warm/hostile labels have been removed, and approximate aliases such as anxious and nervousness remain distinct.

## Quality checks and limits

Official comment partitions provide the starting assignment. Prefer test then dev when retaining a thread. Skip train comments from a retained validation or test thread. Drop duplicates after case, punctuation and Unicode normalization and exclude exact matches to protected local lines. The resulting subsets differ from the original official benchmark. REMAN uses an author-level split and excludes authors of the original local literary train/test sources and benchmark novels. Every exported cue and experiencer matches the exact source substring. A source span that fails that check is omitted. No semantic near-duplicate guarantee is implied by exact matching.

The local span set mixes authored readings and proxy judgments. Check manifest.json for label-by-label support before interpreting scores for rare emotions. Whole-comment votes do not validate phrase boundaries. The current test establishes pipeline behavior and a measurable failure of the phrase-only baseline. Downstream listening quality still requires a separate experiment.

## Reproduce and review

Run python3 build.py here to rebuild the prepared training files using the archived raw files and sibling emotion-v1 directory. The manifest includes source hashes and counts. Run /usr/bin/python3 review.py to regenerate the diagnostic and three offline numbered HTML reader packets with the local GoEmotions ONNX baseline already in this project. The selection samples up to five train requests per intent and chooses the one with the largest displayed baseline emotion score. Ties follow the seeded draw. The 104-case development packet includes 60 assistant intents, 36 contrast examples and 8 changing-emotion passages. Keep the separately protected 200-case benchmark apart from this pilot.

Readers select spans independently and export judgment files. Run python3 review.py path/to/reader-export.json (or up to three different exports) and redirect stdout to a new JSONL file. The importer validates positions and retains votes separately. Only actual submitted files count as human judgments.

## Source provenance

- GoEmotions, Demszky et al., ACL 2020. Google's three public raw CSVs are archived under raw/. The versioned v1 official TSVs provide the allowed partition identifiers. Source and original distribution details: https://github.com/google-research/google-research/tree/master/goemotions
- MASSIVE 1.1, Amazon. The 16,521 English records are from the en-US member of the official archive. The original notice and license are in raw/. Our prepared files select English requests and add separate assistant-authored judgments. https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz
- REMAN 1.0, Evgeny Kim and Roman Klinger, COLING 2018. We converted the curator-accepted XML relation layer and retained source offsets, attribution and modifiers. The archive includes the annotation guidelines, CC BY 4.0 annotation license, and separate note about Project Gutenberg source texts. https://www.ims.uni-stuttgart.de/en/research/resources/corpora/reman/
