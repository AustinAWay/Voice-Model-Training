"""Training-only acoustic feature loss using the existing offline aligner."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.transforms import Resample
from transformers import Wav2Vec2ForCTC


class AcousticFeatureLoss(nn.Module):
    def __init__(self, snapshot: Path):
        super().__init__()
        network = Wav2Vec2ForCTC.from_pretrained(snapshot, local_files_only=True).wav2vec2
        network.encoder.layers = network.encoder.layers[:4]
        self.network = network.requires_grad_(False).eval()
        self.resample = Resample(24000, 16000)

    def features(self, wave, lengths):
        audio = self.resample(wave)
        lengths = (lengths * 2 + 2) // 3
        active = torch.arange(audio.shape[1], device=wave.device)[None] < lengths[:, None]
        mean = (audio * active).sum(1, keepdim=True) / lengths[:, None]
        centered = (audio - mean) * active
        scale = ((centered.square().sum(1, keepdim=True) / lengths[:, None]) + 1e-7).sqrt()
        output = self.network(centered / scale, attention_mask=active.long()).last_hidden_state
        count = self.network._get_feat_extract_output_lengths(lengths)
        mask = torch.arange(output.shape[1], device=wave.device)[None] < count[:, None]
        return output, mask

    def forward(self, generated, recording, lengths):
        with torch.no_grad():
            target, mask = self.features(recording, lengths)
        output, _ = self.features(generated, lengths)
        distance = 1 - F.cosine_similarity(output, target, dim=-1)
        return (distance * mask).sum() / mask.sum().clamp_min(1)
