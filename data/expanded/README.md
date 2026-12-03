# Expanded delivery dataset

Use train.jsonl to fit a new interpreter and validation.jsonl to tune it. Test.jsonl is held out from the training split. All three files use the same schema. Run `python3 -B build_expanded.py` from the voice-interpreter directory to reproduce them. The existing model checkpoints use the original six styles.

Each row supplies the preceding context, spoken line and following context. Give only those fields to the predictor. Each span contains the exact substring, zero-based character offsets (end exclusive), and the set of intended delivery labels for that span. An empty set marks an explicitly neutral delivery. Null intensity means unspecified. Each annotation describes one suggested reading. Simultaneous emotions are listed together. Changes between spans are sequential. No voting or confidence estimates are implied.

The annotation_source field matters when training:

- legacy_stage_direction and authored_line retain the original coarse single-label supervision. Other emotions were never assessed. In a 28-output model, supervise the recorded positive and mask the unassessed fine labels.
- exact_stage_direction maps a whole stage direction such as “remorsefully” to a more specific label. The direction applies to the opening spoken chunk. Additional emotions remain unknown. Keep the evidence and source fields for auditing and exclude them from model inputs.
- authored_spans gives a synthetic intended reading for each marked phrase. Earlier six-style examples from blends.tsv and changes.tsv only assessed the old vocabulary. Expanded scenes.tsv uses the previous 28-label inventory. performance.tsv adds awe, boredom, jealousy, and loneliness plus independent delivery tags. A plausible alternative reading can still differ from the authored one.

The emotion inventory combines six legacy delivery labels with 26 finer categories. Treat warm and hostile as broad delivery descriptions. Fear describes an immediate perceived threat, while anxious can describe anticipation or uncertainty. Gratitude recognizes a benefit received, admiration recognizes a quality in someone else, and envy expresses wanting something someone else has. None of these distinctions forces mutual exclusivity.

`audit.json` gives actual per-label span counts and per-source row counts, including thinly represented categories. Rows derived from a play stay in that play's original split. Identical normalized target lines stay in a single split, including deliberately paired contrasts. The held-out labels are synthetic or derived from cues. Independent listener or reader judgments remain outstanding.

## Delivery annotations

Each span has a `delivery` field. Null means the speaking manner was unassessed. Otherwise it lists positive tags. Unlisted tags may still fit. For `stage_delivery_only` rows, `emotions: null` means no emotion was assessed. In contrast, an explicitly neutral authored span has `emotions: []`. Mask unknown targets during training and evaluation.

Tags describe voice and volume (whispered, shouted, quiet, breathless), timing and phrasing (fast, slow, halting, hesitant, clipped), or tone and communicative intent (flat, formal, sarcastic, playful, reassuring, deadpan). They can coexist. The evidence is an authored performance choice or an explicit written stage direction. Voice measurements and independent human ratings are unavailable. Compare identical spoken lines in performance.tsv to see how context can change the delivery while the emotion stays fixed.

The four additional emotional categories distinguish awe at something extraordinary, boredom with an unstimulating situation, loneliness from missing connection, and jealousy about losing a valued relationship to someone else. Envy remains a separate label for wanting what another person has.
