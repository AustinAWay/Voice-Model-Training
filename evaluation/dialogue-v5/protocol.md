# English dialogue emotion experiment

Use the official DailyDialog conversation partitions from ConvLab revision 745c1796cfe209b469394567f496815d2bc495d2. Hold out the entire official test partition. Remove lower-priority conversations containing a normalized turn of at least six words shared with a higher-priority partition. Priority is test, validation, train. Short stock phrases can recur.

Classify each turn into one of seven source categories. Input is the entire scripted exchange, separated by line breaks. Speaker markup, act labels, and neighboring gold labels are unavailable to the reader. This offline task allows future turns. It does not assess within-turn mixtures or the 27-label comment task.

Compare independently trained local readers with and without dialogue context. Include the pinned open GoEmotions checkpoint, mapped by matching neutral, anger, disgust, fear, joy, sadness and surprise. Tune its decision offsets on the same validation split. The primary metric is micro-F1 across the six emotional labels, counting neutral mistakes as errors. Also report macro-F1 across emotions, accuracy, per-class counts and a paired dialogue bootstrap interval for the difference. Select once on validation, then score the test split once. Keep the existing general reader available.

Source: Yanran Li et al., DailyDialog (IJCNLP 2017), via ConvLab/dailydialog on Hugging Face. CC BY-NC-SA 4.0. This experiment is for noncommercial research.

Before evaluating test labels, add the seven-way j-hartmann/emotion-english-distilroberta-base comparator, using the quantized onnx-community conversion at revision f4407dc20b99ae081ab2e4f089595e70c1609f59. Evaluate raw and validation-adjusted decisions for both open models. Also let each baseline use averaged neighboring logits, selecting the context contribution on validation. Report the six-emotion macro-F1 alongside the primary micro-F1.
