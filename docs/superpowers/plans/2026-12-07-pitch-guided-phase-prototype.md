# Pitch-guided phase mechanism trial

Austin authorized trying a distinctive combination of borrowed methods. Test a continuous pitch controller connected to waveform phase, without claiming novelty or starting another expensive fit before hearing the mechanism.

Prior art inspected: NSF 1904.12088, DDSP 2001.04643, HiFTNet 2309.09493 primary abstracts. These already combine pitch excitation and learned/DSP synthesis. No comprehensive novelty search or novel architecture claim follows.

Two shapes considered: immediately train a pitch-conditioned residual with GAN critics; or first render a deterministic pitch-clock scaffold with paired recorded/predicted controls. Choose the second as a bounded mechanism ablation. Adversarial training and learned phase residual remain unimplemented follow-up work, not implied by this trial.

Use frozen learned frequency strengths. L uses recording-derived continuous pitch and voicing; M changes only pitch to our performer prediction; N changes only voicing to its prediction. M/N keep recorded word timing and all variants keep recorded spectral input, so these are not free-running TTS. Use the same vowel-voicing guard in recorded and predicted controls. Derive source phase from a continuous band-limited harmonic-plus-noise clock and add a smooth minimum-phase envelope phase. Extra learned phase parameters: zero. No Vocos calls for the new clips, no new data or spending. Original checkpoints unchanged.

- [x] Verify pitch periods, clock continuity, voiceless behavior, finite gradients and flat-envelope phase.
- [x] Render L/M/N beside exact prior K and I; verify controls, finite 24kHz clips, and local playback.
- [x] Record prototype limits, prior K rejection, and invalid older G energy-control finding. Commit code/results separately and verify remote branch.
