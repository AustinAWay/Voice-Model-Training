"""Initialize the compact decoder from the active performer's training texts only."""

from contextlib import ExitStack

import torch

from darian_multirate import RANK, convert, projections


class Moments:
    def __init__(self):
        self.count = 0
        self.total = 0
        self.cross = 0

    def observe(self, layer, args, output):
        y = output.flatten(0, 1).float()
        self.count += len(y)
        self.total = self.total + y.sum(0).double()
        self.cross = self.cross + (y.T @ y).double()

    @torch.no_grad()
    def factor(self, layer, pair):
        # The leading output eigenspace minimizes squared activation error
        # at fixed rank. Preserve the discarded component of the mean as bias.
        mean = self.total / self.count
        cov = self.cross / self.count - mean.outer(mean)
        basis = torch.linalg.eigh(cov).eigenvectors[:, -pair[0].out_features :].float()
        pair[0].weight.copy_(basis.T @ layer.weight)
        pair[1].weight.copy_(basis)
        pair[1].bias.copy_(mean.float() + basis @ (basis.T @ (layer.bias - mean.float())))


@torch.no_grad()
def calibrate(parent, rows, rank=RANK):
    """Use free-running durations and prosody, without reading any audio targets."""
    parent.eval()
    moments = {getattr(module, name): Moments() for module, name in projections(parent)}
    with ExitStack() as stack:
        for layer, stats in moments.items():
            stack.enter_context(layer.register_forward_hook(stats.observe))
        for row in rows:
            tokens = torch.tensor([row["tokens"]])
            stress = torch.tensor([row["stress"]])
            speaker = torch.tensor([parent.config.speakers.index(row["speaker"])])
            hidden, mask = parent.encode(tokens, stress, torch.tensor([tokens.shape[1]]), speaker)
            durations = parent.predict_durations(hidden, mask, tokens)
            frames, valid, _ = parent.expand(hidden, durations, mask, speaker)
            states, prosody = parent.predict_prosody(frames, valid)
            parent.decode(states, parent.hard_prosody(prosody), valid)
    if not moments or min(m.count for m in moments.values()) < rank:
        raise ValueError("Insufficient training frames to calibrate the bottlenecks.")
    return convert(parent, moments, rank).eval()


def export(model, path, step, annotation):
    from tiny_voca.text import frontend_fingerprint
    from tiny_voca.train import atomic_save

    from darian_multirate import ARCHITECTURE

    atomic_save(
        {
            "format_version": ARCHITECTURE,
            "rank": model.acoustic_rank,
            "config": model.config.to_dict(),
            "step": step,
            "annotation": annotation,
            "frontend": {"fingerprint": frontend_fingerprint()},
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        path,
    )


def render_window(model, acoustic, frequency, batch, phase):
    """Include the gates' seven-frame radius plus STFT overlap on each side."""
    hop = model.config.hop
    width = batch["mel"].shape[1]
    left = (batch["window_start"] - 10).clamp_min(0)
    count = (batch["context_length"] - left).clamp_max(width + 20)
    frame = left[:, None] + torch.arange(width + 20, device=left.device)
    frame = frame.clamp_max(acoustic.shape[1] - 1)
    state = acoustic.gather(1, frame[..., None].expand(-1, -1, acoustic.shape[-1]))
    audio = model.vocoder(state, frequency.gather(1, frame), count, phase=phase)
    sample = (batch["window_start"] - left)[:, None] * hop
    return audio.gather(1, sample + torch.arange(width * hop, device=left.device))
