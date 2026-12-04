# One-reader vocal tract pilot

Can a small controller learn English speech timing and pitch from 15 minutes, and does a Whisper training signal improve intelligibility? This pilot holds vocal tract anatomy fixed. It tests a standard German speaker model with approximate English phone mappings. Speaker identity, emotion control and zero-shot cloning are outside this fit.

## Replay on an arm64 Mac

Use Python 3.12 with numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, pocketsphinx 5.1.1, praat-parselmouth 0.4.7, cmudict 1.1.3, rapidfuzz 3.14.7, faster-whisper 1.2.1 and ctranslate2 4.9.1. Build [VocalTractLabBackend-dev](https://github.com/TUD-STKS/VocalTractLabBackend-dev/tree/df30392f18dc5e175b577c3ba734caaa65a3927f) from that revision in its source directory:

```sh
clang++ -O3 -std=c++17 -dynamiclib -Iinclude -Iinclude/VocalTractLabApi src/*/*.cpp -o vtl.dylib
```

Place reader 6313's WAV and normalized text files from LibriTTS dev-clean together in a flat directory. Set RECORDS to that directory, VTL to the compiled source directory, WHISPER to the local Systran/faster-whisper-base.en snapshot, and OUT to an empty output directory. From this experiment directory:

```sh
python pilot.py "$RECORDS" "$VTL/vtl.dylib" "$VTL/resources/JD3.speaker" "$OUT" "$WHISPER"
python paragraph.py "$RECORDS" "$VTL/vtl.dylib" "$VTL/resources/JD3.speaker" "$OUT" --whisper "$WHISPER"
python listen.py "$OUT" "$RECORDS"
```

The split is written before fitting. PocketSphinx estimates phone boundaries and Praat estimates pitch. Ridge regression predicts log duration and log pitch from each phone, its neighbors and its position. Both text-only arms use exactly the same fitted weights. The feedback arm chooses one duration multiplier by minimizing Whisper transcription errors on four training lines. The baseline keeps the multiplier at one. Both use the same candidate renders. This tests a small black-box update, not end-to-end differentiable Whisper training.

The copy condition uses measured phone durations and one pitch target per phone. Automatic alignment can fail. Those failures are recorded separately and do not remove a sentence from the controller comparison. The paragraph timing includes parameter prediction, gesture generation and WAV writing. It excludes initialization and dictionary lookup.

The listening form assigns each listener one condition per text, matches playback levels and saves answers in that browser until export. Use independent listeners and compare their transcripts against the reserved texts. Interpret the two subjective ratings separately. Whisper supplies a machine check only.

Source audio and transcripts are from [LibriTTS, Zen et al. (2019)](https://www.openslr.org/60/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pilot synthesizes new renditions and level-matches audio for listening. The NRC and literary confirmation datasets are separate.

After collecting one exported ballot per independent listener, run `python score_listeners.py "$RECORDS" "$OUT/split.json" ballots/*.json`. The output gives the word error numerator and denominator and both mean ratings by condition.

## Pilot result

Of 899.84 seconds offered for fitting, 749.56 seconds aligned with pitch targets (210/238 clips). On six held-out sentences with 66 reference words, Whisper made 5 word edits on recordings, 42 on baseline synthesis and 49 with feedback. Tuning the duration scale on four training sentences reduced training edits from 25 to 21. A seventh item, a continuous 30-word paragraph from four consecutive segments, had 22 baseline edits and 29 with feedback. On the five sentences with successful reference alignment, gesture copies had 39 edits per 52 words, versus 4 on originals. These numbers cover this speaker, mapper and recognizer only.

Median elapsed time over three paragraph renders was 12.92 seconds per ten seconds of baseline audio and 12.49 with feedback. The fixed tract, phone mapping and pitch targets together produced poor machine intelligibility even with timing from recordings. This experiment gives no evidence to promote the Whisper adjustment. Human intelligibility, naturalness and speaker resemblance await blind ratings.
