# Emotion data v1

Train a local reader to identify emotions expressed by the speaker of a particular phrase, using surrounding text. Readers label the exact words, select multiple concurrent emotions when appropriate and start another span when the reading changes. Character offsets are zero-based Unicode code points with an exclusive end. A model score measures evidence for a label. It does not measure emotional intensity.

## Files and starting points

- Open pilot-reader-1.html locally to annotate. Give the other two readers their own numbered copies. Each standalone file contains the same cases in a different order. Save separate judgment downloads. Each reader should work independently. No votes have been collected.
- 50 pilot cases come from training. Discuss disagreements after all three finish. Revise the definitions before sending the 200-case benchmark. Each reader gets an equivalent blind packet. Free-text labels are allowed.
- train-100.jsonl, train-250.jsonl and train-500.jsonl are nested. The 100 generated routine rows in the largest set come from 25 actions in four phrasings. Count them as 25 action families when estimating coverage. Validation has 100 separate passages. These are development labels, not independent human judgments.
- benchmark-blind.jsonl contains 100 distinct routine requests, 80 quotations from four reserved novels, and 20 challenge scenes. The request-heavy mix is deliberate. Report the three strata separately. The key files identify provenance; keep them away from readers. An unannotated test row has no gold answer.
- goemotions contains the pinned original official splits, label order and source README. Stage one predicts a set of labels per entire Reddit comment. Stage two predicts spans in local passages. Keep source splits and annotation scope intact. Use only training splits for weight updates.
- Run python3 build.py here to rebuild packets and audit.json from local source files. Audit includes SHA-256 hashes, per-source counts and label counts. No compute was rented.

## What to label

Identify whose feeling is expressed. A character describing another person's fear might sound neutral. Commands and questions can also be neutral. Compare "What time is it?" during an ordinary appointment with the same question while waiting for emergency news. Use the surrounding passage and preserve plausible disagreement.

Use neutral for a reviewed phrase with no expressed feeling, unclear when the evidence supports incompatible readings, and leave unreviewed text unmarked. For training, an empty emotion list on an explicitly annotated neutral span is a negative example. Null means ambiguous or unassessed; use the annotation scope and case to distinguish. Old source positives provide evidence only for the listed labels. Never treat every missing legacy tag as negative. Legacy warm and hostile are broad tone tags; exclude them from the emotion loss. Map spelling variants such as sad/sadness, amused/amusement, anxious/nervousness, and surprised/surprise explicitly before combining sources. Keep approximate mappings such as anxious/nervousness source-specific until raters confirm them.

## Coverage to track separately

| Axis | Examples |
|---|---|
| Emotion family and subtype | Loss includes sadness, grief, loneliness and disappointment. Threat includes fear and nervousness. Distinguish anger from annoyance, and envy of an advantage from jealousy about a relationship. Allow several families together. |
| Evidence | Explicit feeling, implicit context, irony, negation, quotation, hypothetical feeling, other speaker, unclear. |
| Time and span | One sustained feeling, simultaneous feelings, sequential shift, identical wording in different contexts. |
| Setting and text type | Routine task, question, conversation, narrative quotation, play, online comment. |
| Independence | Source work, scenario family, rewritten action and independent reader. Raw row counts overstate variety when families repeat. |

The reader vocabulary is provisional. Audit weak or missing categories individually. Keep an “other” response and inspect what readers write. Add a subtype when readers can distinguish it reliably and it helps the downstream voice task. Existing weak source labels and small per-class counts do not establish that the model can detect all of these emotions.

## Evaluation after human review

Keep the three independent files. Align spans by the original offsets and compare each label on the same words. Report agreement per label, including positive agreement, and report disputed items separately. For final model comparison, preselect thresholds on validation, compare against the local pretrained reader on identical benchmark text, report false alarms per routine passage, per-label precision and recall, and shift boundaries within one word. Report label support and unanswered spans. Three different reader choices do not imply simultaneous emotions. Report reader agreement before interpreting model scores. Human emotional performance and listener preference require a separate listening test.
