"""Compare custom-text synthesis with a frozen, evaluation-only naturalness judge."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import torch

from darian_voice import Voice
from darian_excitation import ExcitationDecoder, FFT, HOP, RATE, mel_weights


class DSPProbe(ExcitationDecoder):
    pulse_variation = 0.
    match_envelope = False

    def cycle_phase(self,hz):
        clock = (hz.double()/RATE).cumsum(-1)
        cycles = clock.remainder(1).float()
        if self.pulse_variation:
            # Shift successive closure instants around the existing pitch track.
            # Adjacent cycles share endpoints, so timing errors cannot accumulate.
            index = clock.long()
            generator = torch.Generator().manual_seed(931)
            offsets = torch.rand((len(hz), int(index.max())+2), generator=generator).to(hz) * 2 - 1
            shift = torch.lerp(offsets.gather(1,index), offsets.gather(1,index+1), cycles)
            cycles = (cycles + self.pulse_variation*shift).remainder(1.)
        return cycles

    def forward(self,features,noise=None):
        wave,pitch,voiced = super().forward(features,noise)
        n = wave.shape[-1]
        if self.match_envelope:
            weights = mel_weights().to(wave)
            for _ in range(3):
                actual = torch.stft(wave,FFT,HOP,window=self.window,pad_mode='constant',return_complex=True)
                measured = (actual.abs().transpose(1,2) @ weights).clamp_min(1e-5).log()
                correction = ((features-measured).clamp(-1.0,1.0) @ self.interpolation).transpose(1,2)
                wave = torch.istft(actual*(.55*correction).exp(),FFT,HOP,window=self.window,length=n)
        return wave,pitch,voiced


def score(session, wave):
    rms = wave.unfold(0,480,240).square().mean(-1)
    active = rms[rms>10**(-4.5)]
    gain = min(.95/float(wave.abs().max()),10**(-23/20)/float((active.mean() if len(active) else rms.mean()).sqrt()))
    audio = resample_poly((wave*gain).numpy(),2,3).astype('float32')
    return session.run(None,{'wave':audio[None]})[0].item()


def with_performer_pitch(voice,row):
    # Use the same waveform renderer and replace only the oscillator frequency.
    vocoder = voice.model.vocoder
    values = []
    def capture(module,args):
        f0 = args[1]
        values.append(torch.cat((f0, f0[:,-1:]),1).div(200).log())
    def replace(module,args,output):
        return torch.cat((values.pop()[...,None],output[...,1:]),-1)
    with vocoder.register_forward_pre_hook(capture), vocoder.decoder.controls.register_forward_hook(replace):
        return voice.say(row['text'],row['speaker'],'vowels')


@torch.inference_mode()
def run(base, judge, out, split, modes):
    student = base/'student'
    voice = Voice(student/'darian-excitation-20261209/bundle',student/'darian-trained-vowels-20261209/vowels.pt')
    direct = None
    if 'direct' in modes:
        direct = Voice(out.parent/'bundle')
    dec = DSPProbe().eval()
    dec.load_state_dict(voice.model.vocoder.decoder.state_dict())
    voice.model.vocoder.decoder = dec
    opts = ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    session = ort.InferenceSession(str(judge),opts,providers=['CPUExecutionProvider'])
    manifest = student/'darian-tiny-voca-wide/annotations'/f'{split}.jsonl'
    rows = [json.loads(x) for x in manifest.read_text().splitlines()]
    report = []
    for row in rows:
        scores = {}
        for mode in modes:
            dec.pulse_variation = .035 if 'jitter' in mode else 0.
            dec.match_envelope = 'project' in mode
            if mode=='direct':
                wave = direct.say(row['text'],row['speaker'],'direct')
            elif mode=='performer-pitch':
                wave = with_performer_pitch(voice,row)
            else:
                wave = voice.say(row['text'],row['speaker'],'vowels')
            scores[mode] = score(session,wave)
        report.append({'id':row['id'],'text':row['text_hash'],'scores':scores})
    means = {m:np.mean([r['scores'][m] for r in report]) for m in modes}
    result = dict(metric='UTMOS22 predicted naturalness, free-running text, matched playback gain rule',means=means,
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),rows=report)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(means,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','judge','out'):
        p.add_argument(key,type=Path)
    p.add_argument('split',choices=['validation','test'])
    p.add_argument('modes',nargs='+',choices=['baseline','jitter','project','jitter-project','performer-pitch','direct'])
    a=p.parse_args()
    run(a.base,a.judge,a.out,a.split,a.modes)
