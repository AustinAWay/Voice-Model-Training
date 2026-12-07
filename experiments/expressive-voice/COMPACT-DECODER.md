# Compact Darian decoder

This experiment trains a standalone 743,298-parameter sound generator from the existing recorded 80-band log-power features. It does not train the performer or integrate a complete 5M text-to-speech model. Austin's listening review determines whether a checkpoint is useful.

The narrow temporal network predicts complex Fourier coefficients, followed by standard inverse STFT. This approach is inspired by [Vocos](https://arxiv.org/abs/2306.00814). This decoder's weights began with random initialization. Frozen Vocos supplies additional Fourier targets during training, while the original recordings supply waveform reconstruction targets. The inference module imports PyTorch only. It does not import Vocos, load its checkpoint, or call a service.

Input shape is `[batch, frames, 80]`, in natural-log Slaney area-normalized **mel power**. This is the existing feature preparation format, not log mel amplitude. Output is mono 24 kHz audio with exactly `frames * 256` samples. One final feature frame is repeated to support centered inverse STFT. On MPS the neural network runs on GPU and complex inverse STFT runs on CPU with gradients preserved.

The current full performer cannot simply be concatenated with this decoder and called a 5M model. Proposed later allocation is about 0.46M pronunciation, 3.7M performer and feature prediction, and this 0.743M decoder. Performer compression and integration remain separate work.

## Training and recovery

Use the existing local environment and Tiny-Voca source used by the project. No additional recordings, downloads, API calls, or compute purchases are required. `fit_darian_compact_decoder.py --help` lists the required paths. The trainer reuses Tiny-Voca's spectral loss and atomic checkpoint helper. It has a separate loop because its network and frozen teacher targets differ from the source-filter trainer.

A run records its source hashes, annotation hashes, complete feature-content inventory hash, teacher hashes, model dimensions, sampler seed, losses, and device in `recipe.json`. `last.pt` retains weights, optimizer, RNG and step for exact CPU recovery. Repeat the same arguments with a larger step/time bound to resume; data and recipe changes fail closed. Training holds the existing `compute.lock` non-blockingly and never starts another worker behind a live one.

`--init-from` explicitly starts a new recipe from a compatible decoder's weights. It records the parent's hash and updates, resets the optimizer, and starts the new phase's counter at zero. This differs from resuming `last.pt`. `--target-cache` can reuse immutable, content-addressed derived teacher targets after a stopped run. Cache writes stop at 2 GiB and below 5 GiB free. No automatic pruning happens.

The first run exposed a training crop issue during fresh review. Fourier overlap-add needs adjacent synthesis frames. The corrected trainer synthesizes the complete local context and then trims its waveform. The regression test compares crop samples with full-recording inference, including both edges. The original run is preserved, marked as superseded, and its weights are the recorded parent of the corrected phase.

The trainer selects a best checkpoint using the 24 validation readings. They are disjoint from training by text, but used for model selection and human review, so they are development data rather than a fresh final test. No quality conclusion follows from a lower reconstruction loss alone.

## Checks and listening

```sh
PYTHONPATH=/path/to/tiny-voca/src /path/to/python -m unittest discover \
  -s experiments/expressive-voice -p '*compact_decoder.py' -v
```

The checks cover sample lengths, parameter budget, finite gradients, standalone checkpoint inference with Vocos imports blocked, recipe rejection, feature replacement detection, exact next-step recovery, and crop/full-render equality.

`render_compact_decoder.py` loads our decoder checkpoint and recorded validation features. It does not load or import Vocos. It copies A/B/C reference WAVs by their recorded hashes and renders H using only the compact decoder. Playback levels follow the previous test. The comparison explicitly labels recorded-feature reconstruction and leaves the performer out.

Keep recordings, feature caches, target caches, and all weights local under ignored `outputs/`. Commit only code, recipe summaries, hashes and aggregate results.
