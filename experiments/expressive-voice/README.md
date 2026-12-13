# One-voice expressive audition

Can three listeners recognize the intended delivery from one licensed Eleven v4 voice? Forty original lines each have three readings, including ten lines that change delivery in the second sentence. Text before the cue stays untagged. These scripts test explicit direction. They do not test inference from a preceding narrative. Five whole scenes each go to development and reserved test, thirty to training. The pilot tests teacher quality. It is too short for a production voice fit.

Run from this directory using Python 3.9+ on the Mac. No extra packages.

    python3 pilot.py plan
    python3 -m unittest -v
    python3 pilot.py rehearse --limit 120
    python3 review.py rehearsal ballots

Rehearsal uses local test tones and never calls ElevenLabs. Its ledger and ballot IDs are separate. All generated outputs are ignored by Git. Do not place the API key in this checkout or paste it into chat. For agent-run generation, create a password item in macOS Keychain Access named `Voice-Model-Training ElevenLabs` and put the API key in the password field. Alternatively, enter it in the same local zsh session that launches live generation:

    read -rs 'ELEVENLABS_API_KEY?ElevenLabs key: ' && export ELEVENLABS_API_KEY

Use the voice ID covered by your agreement. Set VOICE_ID and RATE to that ID and the effective USD price per 1,000 characters including any voice multiplier. At the public standard rate (0.08), all 120 requests total about $0.36 for 4,499 characters. Actual accepted duration and invoice cost must be measured. The $10 application ceiling uses the supplied price and covers this ledger. Account charges outside this run are separate. Count tags. Regenerations consume budget. Preserve the ledger.

    python3 pilot.py generate --voice "$VOICE_ID" --usd-per-1000 "$RATE" --limit 1

Listen to that first WAV and check history, credit use and voice before continuing. Each invocation defaults to one new clip. On verification:

    python3 pilot.py generate --voice "$VOICE_ID" --usd-per-1000 "$RATE" --limit 119
    unset ELEVENLABS_API_KEY
    python3 review.py live ballots

The create-speech API returns 24 kHz mono PCM. The generator wraps the original samples in WAV. A process lock serializes workers. A SQLite reservation is committed before each network call. A timeout, invalid audio or crash can leave the last charge unresolved. The runner pauses there across restarts. Compare the exact request, text and time with ElevenLabs history and recover the original response where available. Never delete the ledger to retry. A known-good WAV with a mismatched hash needs restoration. Preserve the complete live folder including manifest, ledger and WAVs in a second private location permitted by the license; verify it with the backup command below.

Give the three individual listener HTML files to three different people through a license-permitted channel. The files embed the recordings and work locally. Assign each file once. Each person rates 105 clips in three shuffled blocks and can resume in the same browser. The 15 reserved clips stay out of the development ballots. Ratings include intended delivery, naturalness and whether all the words were clear. The second-sentence items ask about the second sentence. Each person downloads their completed JSON.

    python3 review.py live score path/to/audition-1.json path/to/audition-2.json path/to/audition-3.json
    python3 backup.py live /path/to/private/backup.zip

A clip passes if at least two listeners each identify the cue, score naturalness at least 4/5 and confirm the transcript. Inspect counts by cue and require 84/105 overall before expanding. Each approved JSONL record includes the clean text, cue and character offset, original tagged text, split, model, voice, WAV path, duration, SHA-256 and votes. Keep train and development files separate. The validation rule measures cue recognition among three options, with a fourth “none” option. It does not establish general emotional speech quality.

Provider references: [create speech](https://elevenlabs.io/docs/api-reference/text-to-speech/convert), [v4 audio tags](https://elevenlabs.io/docs/help-center/product/core-capabilities/text-to-speech/how-do-audio-tags-work-with-eleven-v3-and-v4), [custom rates](https://elevenlabs.io/docs/help-center/product/voices/voice-library/what-are-custom-rates-and-credit-multipliers), [API pricing](https://elevenlabs.io/pricing/api).

## Local student

Open http://127.0.0.1:18783/ on the Mac. The playground synthesizes from the latest local checkpoint. Inference uses a pronunciation dictionary, a fitted two-layer acoustic network, and a WORLD waveform synthesizer. Neither the checkpoint nor the inference process needs a teacher API key. The initial fit uses unreviewed synthetic labels. Recognition of emotion, resemblance and naturalness have no human score yet.

The additional recordings use paragraphs from the licensed Standard Ebooks texts pinned in data/narrative-pretraining. student_data.py holds a worker lock, charges the shared ledger before each request and atomically saves the WAVs. Its run manifest retains the source chapter, transcript and requested cue. Never restart an uncertain paid request without reconciling it. Student training reads only training rows. For longer clips local Whisper supplies candidate word boundaries. Exact transcript matches are force-aligned with PocketSphinx. Unmatched passages and failed alignments are excluded from fitting. The model learns phone duration, spectral shape, noise and pitch. fit_expansion.py trains at corpus milestones, verifies each checkpoint on five separate development scenes, and updates the live model by atomic file replacement. The reserved test scenes are excluded.

Use the existing vocal-tract Python 3.12 environment plus pyworld 0.3.5 and setuptools 80.9.0. From this directory:

    python student.py
    python evaluate_student.py
    python playground.py

Local artifacts are in outputs/expressive-voice/student, including acoustic.joblib, training.json and dev.json. The reported development word edits count insertions, deletions and substitutions. They measure recognition on five lines; they do not measure whether it sounds like Darian. Model bytes and licensed audio stay on the Mac. All listened-to outputs from the older teacher playground are outside the student fitting data.

### Sentence-to-waveform pilot

With PyTorch installed alongside the student dependencies, run `python sequence_voice.py`, then `python evaluate_sequence_voice.py`. Training starts from random weights and uses only six-emotion training readings. The validation loss selects the checkpoint from fixed excerpts of separate development readings. Training uses aligned phone and word-gap durations, measured pitch and Fourier magnitudes, plus a loss on synthesized waveforms at two resolutions. At inference, the sentence encoder predicts durations and frame controls. A harmonic-and-noise source and inverse Fourier transform produce audio without WORLD synthesis, reference audio, or pretrained neural weights. PocketSphinx supplies pronunciations and offline alignments; WORLD supplies offline pitch labels. Choose the experimental sentence encoder in the playground to audition arbitrary text. Recordings and checkpoints stay local.

Run `python fit_full_readings.py` for the continuation that covers each aligned recording in overlapping excerpts. Then run `python fit_excitation.py` to fit the waveform's harmonic/noise mix to periodicity measured in voiced training frames. Both stages save a separate selectable checkpoint. Score them with `python evaluate_sequence_voice.py --version sequence-full` and `python evaluate_sequence_voice.py --version sequence-periodicity`. Each evaluation transcribes the same 36 development readings and reports pitch and pauses.

### Retraining the pooled acoustic model

`python student.py --context` retrains the 4.50M network on the original 34,317 aligned phones with wider context. `python fit_phone_readout.py` refits its pooled baseline's output layer with phoneme balancing. Add `--voiced-pitch` to refit only the pitch outputs on voiced targets. The three runs write separate directories named `six-4m5-context`, `six-4m5-balanced` and `six-4m5-voiced`.

Run `python fit_voice_prosody.py VERSION` to fit delivery profiles on training recordings. The pause experiment used `python fit_voice_prosody.py six-4m5-pooled --boundary-pauses`. Replay a comparison with `python evaluate_six_voice.py six-4m5-pooled six-4m5-pauses --adjusted --split test`. Use `--split dialogue` for the 12 new prompts and `--waveform project` for the project generator. The dialogue prompts have transcripts only.

### Darian on Tiny-Voca

See the [4.12M Darian architecture](DARIAN-MULTIRATE.md) for the new decoder, training recipe, public comparison and private evaluation.

From this directory, install `darian-voca-requirements.txt` into a Python 3.12 environment. The following commands use the project's recorded WAVs and its existing train, development and test splits.

```sh
assets="../../outputs/expressive-voice/student/tiny-voca-assets"
export HF_HOME="$assets/hf"
hf download n4ze3m/tiny-voca --revision 5fe06641d0afecb3c04bc9faca2cf64d9b2b1600 --include 'phonemizer/*' --local-dir "$assets"
hf download facebook/wav2vec2-lv-60-espeak-cv-ft --revision ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4
mkdir -p "$HF_HOME/hub/models--facebook--wav2vec2-lv-60-espeak-cv-ft/refs"
printf '%s' ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4 > "$HF_HOME/hub/models--facebook--wav2vec2-lv-60-espeak-cv-ft/refs/main"
python darian_voca.py --steps 600
```

The six conditioning slots represent Darian's six speaking styles. The back end trains fresh weights on complete 24 kHz readings. The pretrained phoneme recognizer supplies duration labels. The pilot starts adversarial training at step 400. A higher `--steps` resumes the last optimizer checkpoint.

For comparison, download the same release's `tiny-voca.pt` as `$assets/upstream.pt`. In the project evaluation environment run `python evaluate_darian_voca.py --released` for its M2 voice and `python evaluate_darian_voca.py` for all six Darian styles.

### More distinct sentences from the local Darian recordings

Run `python prepare_darian_chapters.py inputs` in the local evaluation environment with faster-whisper. It verifies the audio hashes in the existing ledger, retains six-style pilot splits, and adds training-only, single-cue live readings and chapter excerpts. An excerpt must match consecutive words in the original transcript and local Whisper output. Punctuation and case come from the script. The cut uses original 24 kHz samples. Chapters by the two six-style evaluation authors stay out of training. The existing six style indices keep their order, with additional observed labels appended.

Run `python prepare_darian_chapters.py annotate` in the Tiny-Voca training environment. The upstream feature and CTC alignment stages write resumable results under `outputs/expressive-voice/student/darian-tiny-voca-wide/`. Use that directory's config and annotation manifests together. Excerpt timestamps and the requested cue describe the available supervision. A chapter cue applies to the whole recording.

Use `evaluate_darian_voca.py --teacher` to measure the recognizer on the matching recorded development audio. To compare a stable six-style checkpoint, pass `--checkpoint path/to/inference.pt --output result.json`. Add `--split test` only after choosing the candidate on development. The timing covers the CPU text-to-wave call after one warm-up. The real-time factor divides elapsed seconds by generated audio seconds. The timbre diagnostic compares relative power in seven octave bands from 62.5 Hz to 8 kHz in each synthesized and recorded reading. It measures broad spectral balance. Human listening is needed to judge naturalness and speaker resemblance.

Run `evaluate_darian_styles.py --teacher --output teacher-styles.json` for the reference cue calibration. Use `--phrase` or `--checkpoint path/to/inference.pt` to classify generated readings. A logistic classifier learns pitch, timing, energy and spectral differences among the six deliveries of each training text. It predicts the requested cue for each of six readings of a development text after subtracting their shared mean. A uniformly random guess averages 16.7% accuracy. This measures the consistency of acoustic style cues across texts. Human listeners supply the emotion and naturalness judgments.

Pass `--split dialogue` to the speech benchmark for the existing 12 short conversational prompts, two per cue. It reports ASR and warmed synthesis timings. These prompts have transcripts only.

### Learned pulse source experiment

Use `fit_darian_pulse.py` with the scratch-trained continuous release. Supply `--parent` (the export), `--phonemizer` (its pronunciation assets), `--corpus` (the annotated wide corpus), and `--output` (a separate experiment directory). The `check` action checks parameter count, split integrity and sample-exact initialization against the parent. The `train` action fits only the new source controls and resumes automatically from `last.pt`. Set `--steps 100` for a first checkpoint and increase it to continue. The `review` action builds a self-contained blind listening page for the latest saved step or for an explicit `--checkpoint`. It uses development recordings for a level-matched vowel and sentence comparison. The candidate loads through the same `speak_darian.py` entry point as the released voice.
