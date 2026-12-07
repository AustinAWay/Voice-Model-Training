# Darian compact decoder implementation plan

> Execution: implement inline with superpowers:executing-plans. Austin approved the proposed decoder-first experiment in this chat. No additional approval gate is needed for this local experiment.

Goal: produce a standalone compact decoder checkpoint and held-out listening comparisons, with no Vocos dependency at inference. This is the first milestone, not a completed 5M text-to-speech model.

Architecture: a randomly initialized 80-bin log-power feature decoder uses narrow temporal convolution blocks and a Fourier synthesis head. Recorded audio remains the ground truth. Frozen Vocos provides additional training-only Fourier targets to make the initial fit practical. Existing performer checkpoints are read-only and are never optimized. Inference imports PyTorch only.

Constraints: decoder at most 800,000 learned parameters; provisional total budget 460,000 pronunciation + 3,700,000 performer/features + decoder, below 5M. The current performer has NOT been shrunk, so concatenating the existing model with this decoder is over budget and must not be called a deployed 5M model. Existing local corpus only; train/validation text hashes disjoint. No API spending, downloads, purchases, default replacement, data deletion, or checkpoint overwrite. One training coordinator via existing compute.lock. Disk-aware cache bounded at 2 GiB. Atomic resumable checkpoints, input hashes, seeded sampler, failures recorded.

Review focus: log-power vs amplitude mismatch; Fourier edge lengths; finite gradients through CPU synthesis on MPS; resume recipe identity; teacher accidentally present at inference.

- [x] Model: implement CompactDecoder(log_power[B,T,80]) -> wave[B,T*256], with learned Fourier prediction and standard inverse STFT. Verify length, gradients, feature units, and standalone round trip without Vocos.
- [x] Trainer: use existing feature/annotation files, a frozen local teacher only for additional training targets, reconstruction losses against recordings, deterministic crops, atomic full-state resume, and immutable recipe. Verify one optimizer update and resume equivalence on a small local fixture before corpus fit.
- [ ] Fit: run a bounded local first fit, report actual steps and held-out losses. Cache only derived teacher targets. No quality claim based on losses alone.
- [ ] Review: render A original / B frozen Vocos / C previous converted reference / H our decoder, using identical three held-out recordings and playback-level normalization. Verify files and present to Austin.
- [ ] Record and commit code/recipe/results separately; review the diff and preserve all original dirty work. Push the isolated branch after relevant checks. Keep weights and recordings local.
