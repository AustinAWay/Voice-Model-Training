# Darian text sandbox

Open <http://127.0.0.1:18790/> to type English text, choose one of eleven delivery styles, and compare decoders 9, 10, 11 and Y. Playback and WAV downloads use local inference on the Mac CPU. Input is limited to 1,000 characters per request.

The Feature prediction selector now exposes three distinct paths: the original auxiliary mel head, the corpus shape head used for clip 21, and the sentence-specific shape head used for clip 19. The “Reproduce clip 21” button selects its exact text, Curious delivery, decoder 10 and corpus head. Live HTTP output matches the saved clip 21 WAV byte for byte. Clip19 also borrowed recorded timing/prosody, so selecting its head in free-text mode does not reproduce that recording-assisted clip. The user preferred 19 among the head comparisons but still heard robotics; none of these paths is a finished quality fix.

Different sentences are available at <http://127.0.0.1:18789/other-lines-heads-20261208/>. Each has a human recording, recorded features through decoder 10, and both shape heads running from text. The same checkpoints are reused without any new fitting. All six text-generated WAVs match live sandbox generation byte for byte.

This connects the existing text model to the new decoder. It predicts all durations, prosody and acoustic features from typed text. It does not read recordings, stored mel features or reference timing. The Vocos generator is absent from the inference path.

Decoders 9, 10 and 11 passed human review on one sentence they deliberately trained on. The user subsequently rejected the full sandbox as very robotic. The text model and new decoder have not been jointly trained. Correctly normalized recorded-timing/prosody controls still show 5.83 dB average mel-power prediction error on the Curious control; acoustic prediction and the auxiliary head have not been separately cleared. The earlier `isolation-corrected/feature-audit.json` also used raw, unnormalized recorded prosody and must not be used as a correct oracle-prosody measurement. See `darian-text-bridge-result.json` for corrected controls and limits.

## Exact active count

| Component | Neural parameters |
|---|---:|
| Dizione unknown-word pronunciation model | 458,682 |
| Text, duration, prosody and acoustic networks | 4,481,005 |
| Acoustic-to-mel linear prediction head | 15,440 |
| Selected CompactDecoder | 743,298 |
| **Neural total** | **5,698,425** |

There are also **3,044 learned numeric pronunciation table values**, using the project's existing counting convention for `align.json` and `homographs.json`. Total learned values are **5,701,469**, about 14% above the 5M target. Dictionary entries, software and training critics are not neural parameters. Float32 neural weights occupy about 22.79 MB; this is not the total software installation or working memory.

These are the original-path counts. Either shape probe retains the original head to provide total feature power and adds a 15,440-parameter shape head: 5,713,865 neural parameters and 5,716,909 total learned values. The UI and generation receipts show counts for the selected path. Only one shape head is active at a time.

The old complete model counted 4,968,593 learned values. Its 25,862-parameter source-filter renderer is removed from the active model and replaced by the 15,440-parameter mel head plus the 743,298-parameter decoder. Only the selected decoder runs; the counts do not add all saved variants together.

The text model uses 192 channels, four text encoder layers, two prosody layers and five acoustic layers. The decoder uses 128 channels, 256 hidden channels and eight temporal blocks. It receives 80-bin natural-log Slaney mel power and returns 24 kHz mono audio with FFT size 1,024 and hop 256.

## Runtime and restart

The durable runtime and source snapshots are under the primary checkout's ignored `outputs/expressive-voice/runtime/sandbox/`. Existing local Python dependencies were copied into a durable virtual environment. Tiny-Voca source and Dizione source are pinned in `runtime.json`; Dizione source was restored from its official repository. Existing pronunciation weights and dictionaries were reused. No speech weights, recordings or new model assets were downloaded.

Run `zsh experiments/expressive-voice/run_darian_sandbox.sh` from this checkout. A double-click launcher also exists at the primary checkout's `outputs/expressive-voice/sandbox/Start Sandbox.command`. It detects an existing sandbox instead of starting a duplicate. `VOICE_MODEL_ROOT` overrides the primary checkout path; `VOICE_SANDBOX_PORT` overrides port 18790.

Generated WAVs and request receipts, including typed text, stay locally in `outputs/expressive-voice/sandbox/`. No generated text, audio, checkpoints or environment files are committed. The server binds only to 127.0.0.1, accepts same-origin generation requests, serializes inference and honors the shared compute lock. It stops accepting generation below 5 GiB free or above 256 MiB of sandbox output. It never prunes existing files.

The pronunciation frontend comes from [Dizione](https://github.com/n4ze3m/dizione), and the text model architecture comes from [Tiny-Voca](https://github.com/n4ze3m/tiny-voca). Voice weights were trained in the local Darian experiments. The compact Fourier decoder is the project's own trained implementation, inspired by Vocos. Clip 10 used Vocos-style training critics, which are not loaded by this sandbox.

## Validation

The integration test uses actual local checkpoints and blocks Vocos imports. It checks all four decoder choices, deterministic switching, changed audio for changed text, the complete active parameter count, valid 24 kHz WAV responses and invalid/cross-origin/busy requests. Browser checks exercise text entry, generation, style and decoder changes, playback and WAV download. These are functionality checks, not a naturalness benchmark.
