"""Training-only waveform critic on phase-aligned short runs of voiced cycles."""
import torch
from torch import nn
from torch.nn import functional as F


def voiced_cycles(wave, frequency, voiced, lengths, rate, hop):
    # Use trusted voiced frames and require all five sampled cycles to end
    # inside the same contiguous voiced span.
    frame = torch.arange(0, frequency.shape[1], 3, device=wave.device)
    start = frame * hop
    period = rate / frequency[:, frame].clamp_min(50)
    end = ((start + 5 * period).ceil().long() // hop)
    silent = F.pad((voiced < .5).long().cumsum(1), (1, 0))
    valid = (end < lengths[:, None]) & (silent.gather(1, (end+1).clamp_max(voiced.shape[1])) == silent[:, frame])
    b, j = valid.nonzero(as_tuple=True)
    bins = 96
    pos = start[j, None] + period[b, j, None] * torch.arange(5 * bins, device=wave.device) / bins
    left = pos.long()
    samples = torch.lerp(wave[b[:,None], left], wave[b[:,None], left+1], pos-left)
    # Align closure within the first cycle before comparing timbre across unrelated phases.
    closure = samples[:, :bins+1].diff().abs().argmax(1)
    cycles = samples.gather(1, closure[:,None] + torch.arange(4*bins,device=wave.device))
    cycles = cycles - cycles.mean(1, keepdim=True)
    return cycles / (cycles.square().mean(1,keepdim=True)+1e-5).sqrt()


class CycleCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(384,128), nn.LeakyReLU(.2), nn.Linear(128,64), nn.LeakyReLU(.2))
        self.score = nn.Linear(64,1)

    def forward(self, cycles):
        features = self.features(cycles)
        return self.score(features), features


def generator_loss(critic, optimizer, generated, recording, frequency, voiced, lengths, rate, hop):
    real = voiced_cycles(recording,frequency,voiced,lengths,rate,hop)
    if not real.shape[0]:
        return generated.sum()*0
    fake = voiced_cycles(generated,frequency,voiced,lengths,rate,hop)
    critic.requires_grad_(True)
    real_score, _ = critic(real)
    fake_score, _ = critic(fake.detach())
    d_loss = (real_score-1).square().mean() + fake_score.square().mean()
    optimizer.zero_grad(set_to_none=True)
    d_loss.backward()
    optimizer.step()
    critic.requires_grad_(False)
    fake_score, fake_features = critic(fake)
    with torch.no_grad():
        _, real_features = critic(real)
    return (fake_score-1).square().mean() + 2 * (real_features.mean(0)-fake_features.mean(0)).abs().mean()
