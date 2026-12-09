"""Predict native 100-band log magnitudes at 24 kHz, hop 256."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class NativeHead(nn.Module):
    def __init__(self, inputs, width=128):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.layers = nn.ModuleList(nn.Conv1d(width,width,5,padding=2*d,dilation=d)
                                    for d in (1,2,4))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.layers)
        self.output = nn.Linear(width,100)

    def forward(self, frames):
        hidden = self.input(frames)
        for layer,norm in zip(self.layers,self.norms):
            hidden = hidden + F.gelu(layer(norm(hidden).transpose(1,2)).transpose(1,2))
        return (self.output(hidden) * 2 - 4).clamp_min(math.log(1e-5))


def add_pitch(acoustic, f0):
    # Harmonic spacing is useful at low frequencies where the mel bands resolve it.
    centers = 700 * torch.expm1(torch.arange(1,101,device=f0.device) * math.log1p(12000/700)/101)
    angle = 2 * math.pi * centers / f0.clamp_min(40)[...,None]
    return torch.cat((acoustic,angle.cos(),(f0.clamp_min(40).log()-5)[...,None]),-1)


def add_last_frame(features):
    return torch.cat((features,features[:,-1:]),1)


def predict_padded(head, frames):
    radius = 14
    extended = F.pad(frames.transpose(1,2),(radius,radius),mode='replicate')
    return head(extended.transpose(1,2))[:,radius:-radius]
