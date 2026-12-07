# Phase-only compact decoder experiment

Austin approved this experiment after reviewing component swaps. H is robotic; I, with our magnitude and Vocos phase, is nearly acceptable; J is intermediate. This supports testing the phase path first, rather than proving it is the only cause.

Use the existing isolated worktree and existing compact-decoder trainer. Keep all shared and magnitude weights fixed. Add a zero-initialized 28-channel residual phase branch with direct access to normalized input features and frozen hidden features. Train the phase output rows plus residual branch. Mask magnitude gradients and use zero optimizer weight decay. Decoder must remain below 800,000 parameters. No performer training, new data, paid API, Vocos inference dependency, or complete-5M claim.

Reuse existing corpus, content-bound recipes, derived teacher targets and compute lock. The loss tests voiced energy-weighted circular phase matching, temporal phase advance and group delay, plus recorded-wave reconstruction. Preserve prior runs and exact H/I references. Record cumulative lineage counts without resetting history.

- [x] Verify exact parent output at zero residual, fixed magnitude predictions across optimizer updates, circular angle losses, recovery, crop/full-render equivalence, and parameter budget.
- [x] Check two GPU updates, then run a bounded phase-only fit with checkpoints and 24-reading validation. Keep frozen magnitude fingerprints unchanged.
- [x] Verify all validation magnitudes against the original parent checkpoint and render a new candidate beside exact prior H and I. Block Vocos imports during candidate inference.
- [x] Record actual results, unresolved quality limits and user feedback; commit code and result separately, push and verify branch.
