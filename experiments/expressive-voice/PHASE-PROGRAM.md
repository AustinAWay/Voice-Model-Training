# Recurrent phase program

The user rated 1P “pretty good.” That control retains our predicted magnitudes
and restores recording phase. It supports phase as a major contributor on that
line; it does not identify a complete training cause or prove unseen-text quality.

The new decoder freezes the magnitude network and replaces its old linear phase
head with a 32-wide recurrent program. Inputs are predicted log magnitudes and
80-bin log mel power. A GRU carries temporal state, predicts bounded deviations
from Fourier-bin phase advances, and integrates them across the full utterance.
The initial phase combines a deterministic minimum-phase estimate with a learned
offset. Integration uses float64 before wrapping to avoid large-angle rounding.
No recording phase, recording waveform, F0 or emotion label is an inference input.

The phase program has **59,202 parameters**. The complete decoder has **736,323**,
6,975 fewer than the previous decoder. Replacing the decoder in the earlier
complete voice setup would give 5,691,450 neural parameters, still above 5M.

Two variants trained for 4,000 updates each on 881 existing recordings. Both use
identical starting weights and sampling. V combines wrapped phase-advance and
group-delay errors with waveform spectral losses. W prioritizes phase continuity;
its waveform scores are diagnostics. All 24 validation texts are excluded from
phase training. The final bounded checkpoint is used, without validation-based
checkpoint selection. The frozen magnitude parent had previously fitted the old
Curious development sentence; the three current listening texts differ from it.

Phase-specific anti-wrapping, temporal and frequency losses have established
precedent in [neural phase prediction](https://arxiv.org/abs/2403.17378) and
[APNet2](https://arxiv.org/abs/2311.11545). This small recurrent design is not a
reproduction of those models; no pretrained phase weights were imported.

The [listening comparison](http://127.0.0.1:18789/phase-program-20261209/) supplies
recorded mel features to isolate the decoder. V and W generate their own phase;
P uses recording phase. Speech quality awaits human review. The text sandbox is
unchanged, and its separate acoustic-prediction defects remain unresolved.

Each training directory under the primary checkout's ignored
`outputs/expressive-voice/student/` preserves exact executed sources, recipes,
initial/final states, intermediate checkpoints, optimizer/RNG states and logs.
The listening artifact's sources describe rendering and the current trainer;
use each training run's own source archive for its exact historical version.

## Expanded phase generator

At the user's request, the recurrent width increases from 32 to 256. The phase
generator grows from 59,202 to **810,498 parameters**; the complete decoder grows
to **1,487,619**. The hypothetical complete voice would contain **6,442,746 neural
parameters**, excluding the learned pronunciation tables.

The existing trainer accepts `--phase-hidden 256` and the explicitly configured
`--max-decoder-parameters 1500000`. Its default budget remains unchanged. L uses
W's continuity-first objective, optimizer, data split and 4,000-update sampling.
Their initial output behavior is identical despite different internal widths.
The magnitude weights remain fixed. This tests increased phase capacity at
matched exposure; it is not an optimal-size or naturalness claim.

The [expanded comparison](http://127.0.0.1:18789/phase-expanded-20261209/) keeps
the rated P and small W WAVs unchanged. L supplies its own phase, with recorded
mel features still supplied to isolate the decoder. The text sandbox is unchanged.

## Training-signal audit and unaccepted follow-up

The user heard no improvement between 1L and 1W. Both came from different trained
checkpoints; that did not make either successful. The continuity objective's
dominant phase-advance term is invariant to time-constant phase offsets per
frequency band. Its gradient to the initial-phase head was about 8e-10 in the
line1 probe. The weak group-delay term stayed near its original score. These
findings identify a concrete loss blind spot, not a unique physical cause.

The `perceptual` mode starts from L and keeps the magnitude network and parameter
count unchanged. It constructs P-style waveform targets from training recordings,
then trains with waveform spectral losses and fixed locally trained waveform
critics. Those critics use the existing Vocos discriminator implementation and
our prior local training checkpoint; no Vocos generator is used. They are fixed
training losses and are absent from exported inference. Validation uses a
deterministic center crop, while the listening comparison renders full utterances.

F completed 1,200 additional updates, with frozen magnitudes and evaluators
verified unchanged. The follow-up's held-out objective became worse, so it is
not an accepted fix. The [comparison](http://127.0.0.1:18789/phase-training-repair-20261209/)
preserves L and P unchanged; its perceptual quality is not inferred from scores.
