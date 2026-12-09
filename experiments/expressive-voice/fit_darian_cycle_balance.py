"""Estimate robust per-vowel, per-delivery changes against aligned training audio."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from tiny_voca.data import VOWEL_IDS
from darian_voice import Voice
from darian_cycle_balance import CycleBalance


@torch.inference_mode()
def fit(base,out):
    student=base/'student'
    corpus=student/'darian-tiny-voca-wide'
    voice=Voice(student/'darian-pulse-repair/bundle')
    model=voice.model
    c=model.config
    bank=CycleBalance(c.vocab_size,len(c.speakers))
    rows=[json.loads(l) for l in (corpus/'annotations/train.jsonl').read_text().splitlines()]
    seen={r['text_hash'] for r in rows}
    for split in ('validation','test'):
        assert seen.isdisjoint(json.loads(l)['text_hash'] for l in (corpus/'annotations'/f'{split}.jsonl').read_text().splitlines())
    stats=[]; groups=[]
    for row in rows:
        data=torch.load(corpus/'features'/row['path'],weights_only=True)
        tokens,stress,dur=(torch.tensor(row[k]) for k in ('tokens','stress','durations'))
        speaker=c.speakers.index(row['speaker'])
        pitch=[]
        def capture(module,args):pitch.append(args[1][0])
        with patch.object(model,'predict_durations',return_value=dur[None]),model.vocoder.register_forward_pre_hook(capture):
            wave=model.synthesize(tokens[None],stress[None],torch.tensor([len(tokens)]),torch.tensor([speaker]))[0][0]
        owners=torch.arange(len(tokens)).repeat_interleave(dur)
        phone=tokens[owners]
        active=torch.tensor([t in VOWEL_IDS for t in phone.tolist()]) & (data['prosody'][:,1]>.5)
        active[:2]=active[-2:]=False
        active[2:-2] &= owners[:-4]==owners[4:]
        if not active.any():continue
        pairs=[]
        for wav,hz in [(wave,pitch[0]),(data['wave'],200*data['prosody'][:,0].exp())]:
            amp,err=bank.stats(*bank.parts(wav,hz))
            pairs.append(torch.stack([amp[:-1][active],err[:-1][active]],1))
        stats.append(pairs[1]-pairs[0])
        groups.append(torch.stack((phone[active],torch.full_like(phone[active],speaker)),1))
    stats,groups=torch.cat(stats),torch.cat(groups)
    for phone in set(groups[:,0].tolist()):
        idx=groups[:,0]==phone
        prior=stats[idx].median(0).values
        for speaker in range(len(c.speakers)):
            local=stats[idx & (groups[:,1]==speaker)]
            estimate=prior if len(local)==0 else torch.lerp(prior,local.median(0).values,len(local)/(len(local)+128))
            # Refine gain for residual mixing with a five-cycle mean that itself contains noise.
            bank.gain[phone,speaker]=1.3*estimate[1].clamp(-.75,1.)
            bank.color[phone,speaker]=estimate[0].clamp(-.9,.9)
    out.mkdir(exist_ok=True)
    torch.save(bank.state_dict(),out/'balance.pt')
    result=dict(readings=len(rows),frames=len(stats),median_target_minus_source_log_amplitude=stats.median(0).values.tolist(),
                fitted_scalar_count=int(2*12*len(c.speakers)*len(set(groups[:,0].tolist()))))
    (out/'fit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path); p.add_argument('out',type=Path)
    a=p.parse_args()
    fit(a.base,a.out)
