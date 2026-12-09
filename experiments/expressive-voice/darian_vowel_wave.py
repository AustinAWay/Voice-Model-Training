"""Render a learned waveform correction inside vowels on the direct voice."""
import torch
from tiny_voca.model import TinyVoca

from darian_vowel_mask import vowel_mask
from darian_waveform_residual import WaveformResidual


class VowelWavePerformer(TinyVoca):
    def load_correction(self, path):
        saved = torch.load(path,weights_only=True,map_location='cpu')
        self.correction = WaveformResidual(self.config.channels,self.config.hop,width=saved['width'])
        self.correction.load_state_dict(saved['model'])

    @torch.inference_mode()
    def synthesize(self,tokens,stress,lengths,speakers,*args,**kwargs):
        conditioning = []
        def capture(module,inputs):
            conditioning.append(inputs)
        with self.vocoder.register_forward_pre_hook(capture):
            wave,sizes,details=super().synthesize(tokens,stress,lengths,speakers,*args,**kwargs)
        hidden,hz,frames = conditioning[0]
        changed = self.correction(wave,hidden,hz,frames)
        for i,n in enumerate(sizes.tolist()):
            mask=vowel_mask(dict(tokens=tokens[i].tolist(),durations=details['durations'][i].tolist()))
            wave[i,:n]=torch.lerp(wave[i,:n],changed[i,:n],mask)
        return wave,sizes,details
