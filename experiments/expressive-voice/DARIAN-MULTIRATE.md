# Darian under five million learned values

The 11-style model with feed-forward width 632 now fits in **4,120,883 learned values** with the full Dizione frontend. The previous direct model used 4,968,593 on the same basis. The new architecture is opt-in. The current Darian sandbox stays on its existing voice.

| Inference component | Direct | Multirate |
|---|---:|---:|
| Text, duration, prosody and conditioning | 2,510,421 | 2,510,421 |
| Acoustic stack | 1,970,584 | 977,304 |
| Waveform synthesis | 25,862 | 171,432 |
| Pronunciation network and tables | 461,726 | 461,726 |
| Total | 4,968,593 | 4,120,883 |

These are architecture counts. They include the full 458,682-value pronunciation model and 3,044 learned table entries. The private screening tool uses the existing smaller dictionary-trained pronunciation network for consistency with the direct bundle. Training critics and the auxiliary mel projection are absent at inference.

## What changed

The [prior listening experiments](darian-private-listening-result.json) found that substituting recorded voiced interiors brought six of twelve readings within the tolerance for repeated recordings. Aligning timing alone brought zero within tolerance. That motivated spending more of the budget on pulse shape.

* Each of five acoustic blocks factors its attention input and both feed-forward projections through 64 channels. Calibration estimates an output covariance for each projection from up to 96 training rows using predicted timing and prosody. The retained eigenvectors capture the largest variations, and a bias preserves the mean. Calibration uses no development or test rows.
* Three gated, dilated convolutions condition on acoustic state, pitch and seeded excitation. They adjust harmonic gain and phase every 128 samples and noise gain every 64 samples. The corrections start at zero. The original text encoder, style embeddings, duration and prosody networks can stay frozen.
* The trainer renders extra context around waveform crops. A new loss compares relative phase across neighboring harmonics over four pitch periods, ignoring unreliable pitch, unvoiced centers and incomplete windows. The original spectral, mel and optional critic objectives remain available.

## Evidence and limits

The [run records](darian-multirate-result.json) use the two public Tiny-Voca voices. On 12 dialogue prompts per voice, the original and ranks 64 and 96 each produced two Whisper word edits in 282 words. Rank 80 produced three. Rank 64 was the smallest tested match.

After 150 decoder updates on 60 synthetic teacher readings, the rank-64 model and original each had two edits in 298 words on [12 separate prompts](multirate-readings.txt) read by both voices. CPU synthesis took 0.01581 seconds per second of audio versus 0.01542 for the original. Timing varied across runs. Restarting at step 50 reproduced all 224 final tensors exactly.

These small checks measure transcription and training mechanics. The private Darian corpus and checkpoints were unavailable here. Darian timbre, expression and vowel quality remain unmeasured. Keep audio, feature files and checkpoints under ignored local outputs.

## Train and screen Darian locally

Use the existing prepared wide corpus and full-context parent from the December Darian work. Run from this directory in the pinned Tiny-Voca environment with the student worker idle. This example freezes text, duration and prosody. The step count is an initial trial. Repeat with a higher count to resume.

```sh
base=../../outputs/expressive-voice
student="$base/student"
corpus="$student/darian-tiny-voca-wide"
run="$student/darian-multirate-v1"
python fit_darian_windows.py --multirate --decoder-only --device cpu \
  --corpus "$corpus" --parent "$corpus/full-context/last.pt" --output "$run" \
  --feedforward 632 --frames 96 --batch 4 --learning-rate 0.00005 \
  --steps 150 --save-every 50
```

Use the private evaluation environment with its existing work and calibration directories. The first contains `repeated-readings/panel.json` and `mac-direct-coverage/words.py`. The second contains `probe-anchors.json` and `probe.pt`.

```sh
python check_private_darian.py "$base" "$work" "$calibration" \
  --multirate "$run/voice-00150.pt"
```

The screen uses the direct bundle's pronunciation and checks style order. Confirmation runs only after the development checks pass, including non-regressing transcription. A complete voice never receives a vowel-overlay release receipt. Human listening on new text is still required before changing the sandbox. The existing `speak_darian.py` loader also accepts these exports with full Dizione for offline evaluation.

## Reproduce the public checks

Use the versions in [the run records](darian-multirate-result.json) with the pinned Tiny-Voca and Dizione dependencies from [the setup instructions](README.md#darian-on-tiny-voca). Place the same release's `tiny-voca.pt` and `phonemizer/` under `$student/tiny-voca-assets`. Set `asr` to the local Systran faster-whisper-base.en directory. Use fresh output directories.

```sh
student=../../outputs/expressive-voice/student
assets="$student/tiny-voca-assets"
parent="$assets/tiny-voca.pt"
for rank in 64 80 96; do
  python benchmark_multirate.py "$parent" "$assets/phonemizer" "$asr" --rank "$rank"
done
python prepare_multirate_proxy.py "$parent" "$student/public-proxy"
for steps in 50 150; do
  python fit_darian_windows.py --multirate --decoder-only --device cpu \
    --corpus "$student/public-proxy" --parent "$parent" --output "$student/public-compact" \
    --feedforward 640 --frames 96 --batch 4 --learning-rate 0.00005 \
    --steps "$steps" --save-every 50
done
python benchmark_multirate.py "$parent" "$assets/phonemizer" "$asr" \
  --trained "$student/public-compact/voice-00150.pt"
```

## Listen in the public-model sandbox

With the benchmarked public checkpoints in the paths above, run `python multirate_sandbox.py` from this directory and open <http://127.0.0.1:3000/>. The sandbox verifies both checkpoint hashes against the results file. A new training run may produce a different file hash. The default listener is loopback only.

Choose M2 or F2, enter up to 500 characters and select **Generate both**. The players match active speech levels. Start the second player while the first is playing to switch at the same time position, or choose **Play A then B** for complete readings. Download either result as a 24 kHz mono WAV. The server keeps the submitted script and generated audio in memory only.
