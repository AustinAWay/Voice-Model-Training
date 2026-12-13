# Train Darian on the Mac

Unzip the folder on the Mac that has the Darian recordings. Double-click **Train-Darian.command** to start a local CPU run. It makes no network requests and leaves existing voices untouched. If you prefer Terminal, run `bash Train-Darian.command` from the extracted folder.

The launcher looks for the existing checkout in `~/Documents/Codex/2026-12-03/new-chat-3/voice-interpreter`. Set `VOICE_MODEL_ROOT` to the checkout if you moved it. It reuses the Python environment and source libraries in `outputs/expressive-voice/runtime/sandbox`. No runtime or private weights are included in this download.

## What it runs

1. Check the SHA-256 of the direct Darian export in `student/darian-pulse-repair/bundle/voice.pt`, the dictionary and both split manifests under `student/darian-tiny-voca-wide`. Here `student` is under `outputs/expressive-voice`.
2. Use the project's speech and spelling networks. The code still uses PyTorch, Tiny-Voca model code, Dizione text rules and the CMUdict-derived lexicon. The new run loads no third-party neural weights, alignment coefficients or statistical homograph tables. The original project corpus includes synthetic speech and its historical alignments were prepared using an external recognizer.
3. Hold the text, duration and prosody networks fixed. Calibrate the smaller acoustic projections on training scripts and train the acoustic decoder and waveform filters against 881 project training readings. The loss measures how neighboring pitch cycles differ, along with relative harmonic phase and spectral errors. It ignores untrusted pitches for the motion term.
4. Save every 150 steps through step 600. Relaunch to resume. Files stay in the separate `student/darian-project-motion-v1` folder. The shared compute lock prevents a simultaneous local fit.
5. Compare with the direct project baseline on 24 development readings with matched durations and pitch. Check `voice-00600-development.json` for model sizes, mean errors, wins and CPU timings. Lower error and lower CPU seconds per audio second are better. The timing test uses twelve separate text-only readings. These diagnostics cannot establish that the voice sounds more natural.

When the terminal prints **Private comparison ready**, open [the Mac sandbox](http://127.0.0.1:18796/). Select a style, type unfamiliar text and press **Generate both**. Switch during playback to check sustained vowels, consonants, pitch and pauses at the same instant. The sandbox keeps both versions separate. Stop it with Control-C.

The compact training configuration has 3,737,141 learned values including spelling, compared with 4,584,851 for the direct model. This is a design count. The report recomputes it from loaded weights. Keep the existing default until the independent private screening, transcription checks and listening review pass.

## Optional single-file comparison

The cloud sandbox asks for a single verified `voice.pt`. Only use this option if you want to send the file to the private cloud process. The browser checks the digest before upload and the server checks it again before loading. It does not save the checkpoint to disk. The compact preview calibrates on the project's original training scripts and applies the project's earlier measured pitch smoothing and spectral profile. It omits the untrained subframe branch, for 3,591,652 learned values. It cannot train on recordings that stay on your Mac. The Mac workflow above trains a separate model and requires no upload.
