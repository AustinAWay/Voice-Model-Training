# Darian speech synthesis handoff

Austin wants an expressive, intelligible English voice that sounds natural on new text and runs locally on a MacBook. The current experiment trains our own speech weights from random initialization using upstream Tiny-Voca. Focus on the speech playground. The literary emotion reader and codec experiments are separate jobs.

## First minute on Austin’s Mac

```sh
cd /Users/austinway/Documents/Codex/2026-12-03/new-chat-3/voice-interpreter/experiments/expressive-voice
student=../../outputs/expressive-voice/student
run="$student/darian-tiny-voca"
tail -n 8 /tmp/darian-tiny-voca-fit.log
wc -l "$run"/annotations/raw/*.jsonl
if test -f "$run/fit/metrics.jsonl"; then tail -n 1 "$run/fit/metrics.jsonl"; fi
python3 - "$student/compute.lock" <<'PY'
import fcntl, sys
with open(sys.argv[1], "a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Busy. Watch the existing worker.")
    else:
        print("Idle. Check the log and persisted step before resuming.")
PY
```

On December 4 at 12:05 p.m. Central the worker was aligning recordings. All 288 training and 72 development/test WAVs had passed feature preparation. An alignment journal entry counts an attempt. The accepted training count comes from `annotations/annotations.json` after alignment completes. The upstream pipeline then fits 600 optimizer steps on the Mac CPU. The existing command session is `28827` if the new thread can see it. The log and compute lock work across threads.

Wait for the current worker. Check that the journal count, optimizer step, or checkpoint timestamp advances. If it exits early, the lock is free, and fewer than 600 steps are saved, resume with:

```sh
/tmp/voice-darian-voca-env/bin/python -u darian_voca.py --steps 600 >>/tmp/darian-tiny-voca-fit.log 2>&1
```

`fit/last.pt` stores optimizer and sampler state. `fit/inference.pt` stores the speech model. Check the final step in `fit/metrics.jsonl`. A run interrupted before its first optimizer checkpoint needs its incomplete fit directory preserved under a separate name before restarting. The preparation and alignment journals can resume independently. Rebuild the environment and pinned assets using [README.md](README.md) if the temporary environments disappear.

## What changed

- The preceding 4,500,330-parameter acoustic model predicted five snapshots per speech sound. Its phrase-timing variant reused those weights. Our own renderer reproduced recorded pitch movement with 0.53 semitones of median contour error. Predicting the controls from text raised that to 3.18. A repeated inline emotion tag once added 267 ms of silence. The released acoustic reader already fixes that bug.
- The new experiment uses the Apache-2.0 Tiny-Voca encoder, duration predictor, frame-level prosody and acoustic networks, source-filter waveform generator, and upstream trainer at commit `b1088725a65b55253ff225bff693a2929ed95c71`. Six conditioning slots represent styles of one voice. Total inference parameters are 4,538,827. Audio is 24 kHz. The pretrained phoneme recognizer only labels boundaries offline. The public Tiny-Voca speech checkpoint is used separately for comparison.
- This is a compressed pilot schedule. It switches on waveform critics after 400 spectral-only steps. Upstream reports 104,737 training steps on 17.6 hours for its released model. [Upstream recipe](https://github.com/n4ze3m/tiny-voca/blob/b1088725a65b55253ff225bff693a2929ed95c71/docs/model.md)
- The local pilot starts with **48 distinct training scripts, six deliveries each, 27 minutes 58 seconds before alignment**. Six development scripts and six test scripts are disjoint by text. Across the three local recording directories (`six-emotions`, `live`, `student-data`) the WAV inventory totals about 91 minutes including development, test, and longer chapters. Only the six-style training split enters this pilot. No new clips, API calls to a voice service, or rented compute were needed.

## Compare before changing the default

Run these after the worker stops. They use free-running audio and the same local Whisper base.en recognizer, with beam 1 and seed 73. They require the Git checkout and the local evaluation assets.

```sh
voca_eval() {
  PYTHONPATH=/tmp/voice-tiny-voca-b108/src:/tmp/voice-dizione-src/src \
    /tmp/tract-pilot/venv/bin/python -u -c 'import site,runpy; site.addsitedir("/tmp/voice-efficiency/pocket-venv/lib/python3.12/site-packages"); runpy.run_path("evaluate_darian_voca.py",run_name="__main__")' "$@"
}
voca_eval
voca_eval --training-probe
voca_eval --released
```

| Comparison | Scope | Observed |
|---|---|---|
| Prior Darian phrase timing, our waveform generator | 36 development readings, 630 words | 45 word edits, median duration error 0.20 s, contour error 3.18 semitones |
| Prior Darian, curious style | Six development texts, 105 words | 7 word edits |
| Public Tiny-Voca, M2 voice | Same six texts, 105 words | 1 word edit. Does not measure Darian voice fidelity or emotion. |
| New Darian Tiny-Voca | All 36 development readings | Pending. Read `darian-dev.json` after evaluation. |

The training probe uses two accepted scripts read in all six styles. If familiar and unfamiliar texts both transcribe poorly, investigate how far the run has converged and check the original alignments. If familiar texts are clear and unfamiliar ones are weak, prioritize more distinct, verified training sentences. Keep the development denominator intact even if the annotator rejects recordings. Transcription and pitch are diagnostics. Austin’s criterion for promotion is whether the voice sounds better on real new text.

## Local playback and records

The existing playground at **http://127.0.0.1:18787/** serves the prior Darian fits. Its default is the pooled Darian WORLD variant. To compare the prior project waveform select [phrase timing and intonation](http://127.0.0.1:18787/?version=six-4m5-phrase-shapes-project).

The new preview path passed an isolated 24 kHz HTTP smoke test. Its real Darian checkpoint still needs evaluation and playback verification. After evaluating a checkpoint, retain its hash and publish that exact file locally as `$run/preview.pt` via temporary copy and atomic rename. Restart the playground with the new Git code and Tiny-Voca dependencies, then verify a real POST to `/generate` returns a mono 24 kHz WAV. Use `?version=darian-tiny-voca` to select the pilot. It accepts one style per reading. Preserve the previous default for comparison.

```sh
# Run after stopping the existing playground listener on port 18787.
VOICE_PLAYGROUND_PORT=18787 PYTHONPATH=/tmp/voice-tiny-voca-b108/src:/tmp/voice-dizione-src/src \
  /tmp/tract-pilot/venv/bin/python -u -c 'import site,runpy; site.addsitedir("/tmp/voice-efficiency/pocket-venv/lib/python3.12/site-packages"); import torch; torch.set_num_threads(2); runpy.run_path("playground.py",run_name="__main__")'
```

Keep WAVs and weights local. Commit the recipe, checkpoint hashes and aggregate results under the existing Austin Way Git identity. Add the accepted clip count, completed step count, development comparison and listening outcome to the existing AFFiNE card **Darian on the Tiny-Voca architecture**, ID `lQlVbI0n6F` on board `B81Oe1lw9yoF3HH1nWY3Y`. Use existing local audio before proposing additional purchases.
