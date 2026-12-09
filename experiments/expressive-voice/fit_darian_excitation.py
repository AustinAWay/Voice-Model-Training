"""Fit source and filter controls from local waveform crops, pitch and voicing."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from darian_excitation import ExcitationDecoder, analyze, HOP


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spectral_loss(wave,ref):
    losses = []
    for size in (256,512,1024,2048):
        window = torch.hann_window(size)
        def spec(x):
            return torch.stft(x,size,size//4,window=window,return_complex=True).abs()
        p,t = spec(wave),spec(ref)
        losses.append(((p-t).norm(dim=(1,2))/t.norm(dim=(1,2)).clamp_min(.5)).mean() +
                      (p.clamp_min(.005).log()-t.clamp_min(.005).log()).abs().mean())
    return torch.stack(losses).mean()


def train(base,name,steps):
    torch.manual_seed(117)
    torch.set_num_threads(3)
    corpus=base/'student/darian-tiny-voca-wide'
    out=base/'student'/name
    out.mkdir()
    files={s:corpus/'annotations'/(s+'.jsonl') for s in ('train','validation','test')}
    rows={s:[json.loads(l) for l in f.read_text().splitlines()] for s,f in files.items()}
    seen=set()
    for split in rows.values():
        texts={r['text_hash'] for r in split}
        assert not seen.intersection(texts)
        seen.update(texts)
    def load(row):
        d=torch.load(corpus/'features'/row['path'],weights_only=True)
        mel=analyze(d['wave'][None])[0]
        return mel,d['wave'],d['prosody']
    model=ExcitationDecoder()
    opt=torch.optim.AdamW(model.parameters(),lr=.0008)
    train_set=[load(r) for r in rows['train']]
    validation=[load(r) for r in rows['validation']]
    @torch.no_grad()
    def evaluate(examples):
        scores=[]
        for mel,wave,prosody in examples:
            produced,pitch,_=model(mel[None])
            mask=prosody[:,1]>.5
            cents=float(((pitch[0,:-1]-prosody[:,0])[mask].abs().mean())*1200/math.log(2)) if mask.any() else None
            scores.append((float(spectral_loss(produced,wave[None])),cents))
        return sum(s[0] for s in scores)/len(scores),scores
    baseline,_=evaluate(validation)
    best=float('inf')
    history=[]
    width=min(40,min(len(item[2]) for item in train_set))
    for step in range(1,steps+1):
        batch=[]
        for j in torch.randint(len(train_set),(4,)):
            x,w,p=train_set[j]
            pos=int(torch.randint(len(p)-width+1,()))
            batch.append((x[pos:pos+width+1],w[pos*HOP:(pos+width)*HOP],p[pos:pos+width]))
        x,w,p=map(torch.stack,zip(*batch))
        wave,pitch,voiced=model(x,torch.randn_like(w))
        mask=p[:,:,1]
        pitch_error=((pitch[:,:-1]-p[:,:,0]).abs()*mask).sum()/mask.sum().clamp_min(1)
        # Omit crop boundaries where neighboring waveform samples were unavailable.
        reconstruction=spectral_loss(wave[:,1024:-1024],w[:,1024:-1024])
        loss=reconstruction+5*pitch_error+F.binary_cross_entropy_with_logits(voiced[:,:-1],mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.param_groups[0]['lr']=.00008+.00072*.5*(1+math.cos(math.pi*step/steps))
        opt.step()
        if step%500==0 or step==steps:
            score,_=evaluate(validation)
            history.append([step,score])
            print(history[-1],flush=True)
            if score<best:
                torch.save(dict(model=model.state_dict(),step=step),out/'decoder.pt')
                best=score
    saved=torch.load(out/'decoder.pt',weights_only=True)
    model.load_state_dict(saved['model'])
    test,details=evaluate([load(r) for r in rows['test']])
    report=dict(training='Random initialization; real dataset waveforms, pitch and voicing. No teacher.',
                seed=117,train=len(train_set),validation=len(validation),test=len(details),
                manifests={k:sha(p) for k,p in files.items()},steps=steps,selected=saved['step'],
                parameters=sum(p.numel() for p in model.parameters()),validation_initial=baseline,
                validation_selected=best,validation_history=history,test_spectral_loss=test,test_details=details,
                decoder_sha256=sha(out/'decoder.pt'),quality='Awaiting listening.')
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(best,test,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('name')
    parser.add_argument('--steps',type=int,default=3000)
    args=parser.parse_args()
    with (args.base/'student/compute.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args.base,args.name,args.steps)
