"""Predict the vowel spectrum using articulatory context around each frame."""
import torch
from torch import nn


class VowelContext(nn.Module):
    def __init__(self, hidden, vocab):
        super().__init__()
        self.projection = nn.Linear(hidden,48)
        self.phone = nn.Embedding(vocab,24)
        self.head = nn.Sequential(nn.Linear(5*48+3*24+80+5,256),nn.LayerNorm(256),nn.SiLU(),
                                  nn.Linear(256,192),nn.SiLU(),nn.Linear(192,80))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def gather_frames(hidden, tokens, durations):
        frame = torch.arange(len(hidden))
        offsets = torch.tensor([-7,-3,0,3,7])
        contexts = hidden[(frame[:,None]+offsets).clamp(0,len(frame)-1)]
        active = durations>0
        ids, spans = tokens[active],durations[active]
        owner = torch.arange(len(ids)).repeat_interleave(spans)
        phones = ids[(owner[:,None]+torch.tensor([-1,0,1])).clamp(0,len(ids)-1)]
        start = (spans.cumsum(0)-spans)[owner]
        pos = (frame-start+.5)/spans[owner]
        timing = torch.stack((pos,(torch.pi*pos).sin(),(torch.pi*pos).cos(),
                              (spans[owner].float()/10).log(),(frame+.5)/len(frame)),1)
        return contexts, phones, timing

    def forward(self, contexts, phones, timing, original):
        h = self.projection(contexts).flatten(1)
        x = torch.cat((h,self.phone(phones).flatten(1),timing,original*.25),-1)
        return self.head(x)
