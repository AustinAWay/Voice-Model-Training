"""Evaluate a pulse/noise routing change with identical model weights and input."""
import argparse
import html
import json
from pathlib import Path

import torch
from darian_voice import Voice
from native_acoustics import NativeHead, add_last_frame, predict_padded
from render_compact_decoder import write_wave, sha
from voice_tester import document


def periodicity(wave):
    frames = wave.flatten().unfold(0,960,256)
    frames = frames - frames.mean(-1,keepdim=True)
    lag = torch.arange(48,401)
    corr = torch.fft.irfft(torch.fft.rfft(frames,n=2048).abs().square())
    energy = torch.nn.functional.pad(frames.square().cumsum(-1),(1,0))
    denom = (energy[:,960-lag]*(energy[:,-1:]-energy[:,lag])).clamp_min(1e-10).sqrt()
    return (corr[:,lag]/denom).amax(-1)


@torch.inference_mode()
def run(base,out):
    student = base/'student'
    corpus = student/'darian-tiny-voca-wide'
    audition = base/'vocos-audition-20261207'
    original = audition/'darian-excitation-20261209'
    voice = Voice(student/'darian-excitation-20261209/bundle')
    decoder = voice.model.vocoder.decoder
    weights = torch.load(student/'native-acoustics-20261209/bridge.pt',weights_only=True)
    bridge = NativeHead(weights['inputs']).eval()
    bridge.load_state_dict(weights['model'])
    control_id = json.loads((audition/'line1-input-control/manifest.json').read_text())['recording_id']
    out.mkdir()
    results = {}
    def evaluate(row,render=False):
        data=torch.load(corpus/'features'/row['path'],weights_only=True)
        mel=predict_padded(bridge,add_last_frame((data['mel'][None]+5)/5))
        parts=[]
        hook=decoder.controls.register_forward_hook(lambda module,args,output:parts.append(output))
        try:
            decoder.gate_pulses=False
            before,pitch,voicing=decoder(mel)
            decoder.gate_pulses=True
            after,pitch2,voicing2=decoder(mel)
        finally:
            hook.remove()
        torch.testing.assert_close(parts[0],parts[1],atol=0,rtol=0)
        torch.testing.assert_close(pitch,pitch2,atol=0,rtol=0)
        v=voicing[0,:-1].sigmoid()
        m=(parts[0][0,:-1,102:]+voicing[0,:-1,None]+1.5).sigmoid().mean(-1)
        t=((v-.25)*2).clamp(0,1)
        new_m=m*t.square()*(3-2*t)
        ref=data['wave']
        label=data['prosody'][:,1]>0
        active=ref.reshape(-1,256).square().mean(1)>10**(-4.5)
        periodic=torch.stack([periodicity(w) for w in (ref,before,after)],-1)
        # Measure periodicity only inside stable regions of a single voicing label.
        frame_labels=label.unfold(0,4,1)
        levels=ref.unfold(0,960,256).square().mean(1)
        group={}
        for i,key in enumerate(('unvoiced','voiced')):
            mask=active & (label==bool(i))
            segment=(frame_labels==bool(i)).all(-1) & (levels>10**(-4.5))
            group[key]=dict(frames=int(mask.sum()),sum_mix=float(m[mask].sum()),sum_new_mix=float(new_m[mask].sum()),
                            windows=int(segment.sum()),periodicity_sums=periodic[segment].sum(0).tolist(),
                            error_sums=(periodic[segment,1:]-periodic[segment,:1]).abs().sum(0).tolist())
        if render:
            for label,wave in [('baseline',before),('gated',after)]:
                write_wave(wave,out/f'recording-{label}.wav')
            assert sha(out/'recording-baseline.wav')==sha(original/'darian.wav')
        return group
    for split in ('validation','test'):
        groups=[]
        for line in (corpus/'annotations'/(split+'.jsonl')).read_text().splitlines():
            row=json.loads(line)
            if split=='test' or row['id']==control_id:
                groups.append(evaluate(row,split=='validation'))
        current={}
        for key in ('unvoiced','voiced'):
            items=[g[key] for g in groups]
            frames=sum(x['frames'] for x in items)
            windows=sum(x['windows'] for x in items)
            current[key]=dict(frames=frames,windows=windows,
                mixer_mean=[sum(x[k] for x in items)/frames for k in ('sum_mix','sum_new_mix')],
                periodicity_mean=[sum(x['periodicity_sums'][j] for x in items)/windows for j in range(3)],
                periodicity_mae=[sum(x['error_sums'][j] for x in items)/windows for j in range(2)])
        results[split]={'readings':len(groups),**current}
    line='The last train leaves in ten minutes. Can we still make it?'
    sequence=[]
    hook=decoder.register_forward_pre_hook(lambda module,args:sequence.append(args[0].clone()))
    for gated,label in [(False,'baseline'),(True,'gated')]:
        decoder.gate_pulses=gated
        write_wave(voice.say(line,'curious','gated' if gated else 'darian'),out/f'text-{label}.wav')
    hook.remove()
    assert len(sequence)%2==0 and len(sequence)>0
    half=len(sequence)//2
    for a,b in zip(sequence[:half],sequence[half:]):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert sha(out/'text-baseline.wav')==sha(original/'text.wav')
    def player(file,label):
        return f'<p>{html.escape(label)}<audio controls src="{file}.wav"></audio></p>'
    body='<h1>Darian voice texture</h1>'
    for key,title in [('recording','Same repaired recording features'),('text','Same text, timing and delivery')]:
        body+=f'<h2>{title}</h2>'+player(key+'-baseline','Original Darian')+player(key+'-gated','Darian with pulse suppression')
    (out/'index.html').write_text(document('Darian voice texture',body))
    results.update(status='awaiting listening',intervals='Active 40 ms windows, stable tracker label. Periodicity columns: recording, baseline, gated; errors: baseline, gated.',
                   source_control='Identical decoder features, controls, sample pitch, noise seed, and weights. Only periodic versus noise mixing changes.',
                   training_steps=0,parameters=voice.parameters,files={p.name:sha(p) for p in out.glob('*.wav')})
    (out/'result.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results['test'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    run(args.base,args.out)
