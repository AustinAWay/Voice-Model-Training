"""Compare vowel interiors against real references, then test on free-running text."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from torch.nn.functional import cosine_similarity

from compare_darian_renderers import score
from darian_voice import Voice
from darian_vowel_mask import vowel_mask
from darian_vowel_filter import VowelFilter
from check_darian_voicing import periodicity


@torch.inference_mode()
def run(base,judges,out,split,mode):
    student=base/'student'
    direct=student/'darian-pulse-repair/bundle'
    previous = Voice(direct)
    if mode=='resynthesis':
        candidate = Voice(direct, renderer_weights=out/'renderer.pt')
    elif mode=='balance':
        candidate = Voice(direct,cycle_balance=out/'balance.pt')
    else:
        from darian_pulse_units import PulseUnitPerformer, PulseUnits
        from darian_vowel_wave import VowelWavePerformer
        candidate = Voice(direct)
        cls = PulseUnitPerformer if mode=='units' else VowelWavePerformer
        performer = cls(candidate.model.config)
        performer.load_state_dict(candidate.model.state_dict())
        candidate.model = performer.eval()
        if mode=='units':
            performer.units = PulseUnits(out/'units.npz')
        else:
            performer.load_correction(out/'wave.pt')
    voices = [previous,candidate]
    c=voices[0].model.config
    measure=VowelFilter(c.vocab_size,len(c.speakers))
    corpus=student/'darian-tiny-voca-wide'
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    judge=ort.InferenceSession(str(judges/'utmos22.onnx'),opts,providers=['CPUExecutionProvider'])
    speaker_judge=torch.jit.load(str(judges/'pod/portable-judges/archive/ecapa-24k.pt')).eval()
    dest=out/('words-'+split)
    dest.mkdir(exist_ok=True)
    items=[]; results=[]
    for line in (corpus/'annotations'/f'{split}.jsonl').read_text().splitlines():
        row=json.loads(line)
        data=torch.load(corpus/'features'/row['path'],weights_only=True)
        ref=data['wave']
        style=torch.tensor(c.speakers.index(row['speaker']))
        tokens,durations,stress=(torch.tensor(row[k]) for k in ('tokens','durations','stress'))
        mask=vowel_mask(row)
        interior=torch.nn.functional.pad(mask,(512,512)).unfold(0,1024,256).amin(-1)==1
        stable=mask.unfold(0,960,256).amin(-1)==1
        ref_period=periodicity(ref)[stable]
        target=measure.describe(measure.spectrum(ref).abs().square())[interior]
        ref_speaker=speaker_judge(ref[None]).flatten()[None]
        # Analyze each vowel at its own tracked pitch, which prevents a simple
        # pitch error from dominating harmonic balance and cycle variability.
        ctr=torch.where(interior[:-1] & (data['prosody'][:,1]>.5))[0]
        ctr=ctr[(ctr>=8)&(ctr+8<len(data['prosody']))]
        def harmonic_stats(w,f):
            from fit_darian_vowel_wave import cycles,texture
            indices=256*ctr[:,None]+torch.arange(-2048,2048)
            y=cycles(w[indices],f[ctr])
            harmonics,_=texture(y)
            variability=(y[:,64:]-y[:,:-64]).square().mean(1).sqrt()
            return harmonics,variability
        target_h,target_v=harmonic_stats(ref,200*data['prosody'][:,0].exp())
        metrics=[]; aligned=[]
        for key,voice in zip(('direct',mode),voices):
            pitch=[]
            def capture(module,args):pitch.append(args[1][0])
            with patch.object(voice.model,'predict_durations',return_value=durations[None]),voice.model.vocoder.register_forward_pre_hook(capture):
                wav=voice.model.synthesize(tokens[None],stress[None],torch.tensor([len(tokens)]),style[None])[0][0]
            aligned.append(wav)
            desc=measure.describe(measure.spectrum(wav).abs().square())[interior]
            energy,flat=(desc-target).abs().chunk(2,-1)
            p=periodicity(wav)[stable]
            free=voice.say(row['text'],row['speaker'],'direct')
            sid=row['id']+'-'+key
            sf.write(dest/(sid+'.wav'),free.numpy(),24000,subtype='FLOAT')
            items.append(dict(id=sid,text=row['text']))
            h,v=harmonic_stats(wav,pitch[0])
            metrics.append([float(energy.mean()),float(flat.mean()),float((p-ref_period).abs().mean()),
                            score(judge,free),float(cosine_similarity(ref_speaker,speaker_judge(free[None]).flatten()[None])),float((h-target_h).abs().mean()),float((v-target_v).abs().mean()),float(v.mean()),float(target_v.mean()),float(p.mean()),float(ref_period.mean())])
        assert torch.equal(aligned[0][mask==0],aligned[1][mask==0])
        results.append(dict(id=row['id'],metrics=metrics))
    report=dict(split=split,readings=len(results),metrics=['vowel log-band-power MAE','vowel flatness MAE','vowel periodicity MAE','free-text predicted naturalness','free-text speaker similarity','pitch-normalized harmonic MAE','cycle variation MAE','mean cycle variation','mean reference cycle variation','max-autocorrelation periodicity','recording max-autocorrelation periodicity'],
                modes=['direct',mode],means=np.mean([r['metrics'] for r in results],axis=0).tolist(),rows=results)
    (out/(split+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    (dest/'list.json').write_text(json.dumps(items))
    print(report['means'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','judges','out'):
        p.add_argument(key,type=Path)
    p.add_argument('split',choices=['validation','test'])
    p.add_argument('mode',choices=['units','wave','balance','resynthesis'])
    a=p.parse_args()
    run(a.base,a.judges,a.out,a.split,a.mode)
