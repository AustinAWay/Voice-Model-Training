"""Correct text-predicted vowel envelopes on the native decoder's input grid."""
import torch
from torch import nn
from torch.nn import functional as F

from darian_vowel_mask import vowel_mask


class InputCorrection(nn.Module):
    def __init__(self, vocab, speakers):
        super().__init__()
        self.phone = nn.Embedding(vocab,12)
        self.style = nn.Embedding(speakers,6)
        self.regression = nn.Sequential(nn.Linear(71,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,25))
        nn.init.zeros_(self.regression[-1].weight)
        nn.init.zeros_(self.regression[-1].bias)

    @staticmethod
    def columns(features, tokens, durations, speaker):
        # Zero-duration boundary symbols have no acoustic context.
        keep = durations>0
        phones, spans = tokens[keep], durations[keep]
        idx = torch.arange(len(phones)).repeat_interleave(spans)
        start = (spans.cumsum(0)-spans)[idx]
        phase = (torch.arange(len(idx))-start+.5)/spans[idx]
        coarse = features[0,:-1].reshape(-1,25,4).mean(-1)
        context = torch.stack((phones[(idx-1).clamp_min(0)], phones[idx], phones[(idx+1).clamp_max(len(phones)-1)]),-1)
        pos = torch.stack((phase,phase.square(),(phase*torch.pi).sin(),spans[idx].log()/4),-1)
        return coarse,context,pos,speaker.expand(len(idx))

    def forward(self, coarse, context, pos, speaker):
        x = torch.cat((coarse.clamp(-12,5)/5,self.phone(context).flatten(1),pos,self.style(speaker)),-1)
        return 3*self.regression(x).tanh()

    def render(self, performer, original, features, pitch, tokens, durations, speaker):
        delta = self(*self.columns(features,tokens,durations,speaker))
        delta = F.interpolate(delta[:,None],size=100,mode='linear',align_corners=False)[:,0]
        phones = tokens.repeat_interleave(durations)
        delta = delta*performer.vowel_filter.vowels[phones,None]
        changed = features + torch.cat((delta,delta[-1:]))[None]
        decoder = performer.vocoder.decoder
        def keep_pitch(module,args,controls):
            return torch.cat((pitch[...,None],controls[...,1:]),-1)
        hook = decoder.controls.register_forward_hook(keep_pitch)
        try:
            wave = decoder(changed)[0][0]
        finally:
            hook.remove()
        wave = performer.vowel_filter.render(wave,tokens,durations,speaker)
        mask = vowel_mask({'tokens':tokens.tolist(),'durations':durations.tolist()})
        return torch.lerp(original,wave,mask)
