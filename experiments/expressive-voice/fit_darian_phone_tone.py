"""Fit speaker resonance distributions within each phoneme on the training partition."""
import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F
from tiny_voca.data import AnnotatedDataset
from tiny_voca.train import atomic_save,check_leakage

from darian_envelope import PhoneToneHead
from fit_darian_waveform_residual import aligned_conditioning
from fit_darian_windows import frontend_size
from speak_darian import load_voice
from pilot import fingerprint


@torch.no_grad()
def collect(model, head, train):
    rows = []
    for i in range(len(train)):
        item = train[i]
        h, f0, lengths = aligned_conditioning(model,item)
        generator = torch.Generator().manual_seed(540+i)
        noise = torch.randn(1,int(lengths[0])*head.hop,generator=generator)
        x = model.vocoder(h,f0,lengths,noise=noise)
        freq, native = head.analyze(x)
        ref, target = head.analyze(item['wave'][None])
        n = h.shape[1]
        power = freq[0,:,:n].abs().square().T
        ref_energy = ref[0,:,:n].abs().square().mean(0)
        tags = torch.repeat_interleave(item['tokens'],item['durations'])
        # Omit very quiet frames, where ratios mostly characterize the noise floor.
        keep = ((ref_energy > .001*ref_energy.max()) & (power.mean(1)>.001*power.mean(1).max()))
        index = torch.where(keep)[0][::2]
        rows.append((h[0,index].half(), native[0,index].half(), target[0,index].half(),
                     (power[index]/power[index].mean(1,keepdim=True).clamp_min(1e-8)).half(), tags[index]))
    return [torch.cat(parts) for parts in zip(*rows)]


def fit(args):
    torch.set_num_threads(2)
    torch.manual_seed(605)
    model=load_voice(args.parent,args.phonemizer)
    if isinstance(getattr(model.vocoder, "head", None), PhoneToneHead):
        raise ValueError("Choose a parent without phone-specific tone controls.")
    h=PhoneToneHead(model.config)
    total=sum(p.numel() for m in (h,model) for p in m.parameters())+sum(frontend_size(args.phonemizer))
    if total>5_000_000:raise ValueError("Over inference budget")
    def dataset(split):
        return AnnotatedDataset(args.corpus/'annotations'/f'{split}.jsonl',model.config,cache=False,voiced_vowels=True)
    train=dataset('train')
    if any(r['split']!='train' for r in train.rows):raise ValueError("Expected train rows")
    check_leakage(train,dataset('validation'))
    recipe=dict(parent=fingerprint(args.parent),train=train.fingerprint,annotation=train.annotation,version=1)
    cache=args.output/'frames.pt'
    if cache.exists():
        data=torch.load(cache,weights_only=True)
        if data['recipe']!=recipe:raise ValueError("Cache mismatch")
        arrays=data['arrays']
    else:
        arrays=collect(model,h,train)
        atomic_save(dict(recipe=recipe,arrays=arrays),cache)
    hidden,native,target,power,labels=arrays
    print(f'{len(labels)} voiced or active training frames, {total} learned parameters',flush=True)
    opt=torch.optim.AdamW(h.phone.parameters(),lr=.003)
    for _ in range(700):
        ix=torch.randint(len(labels),(768,))
        loss=F.cross_entropy(h.phone(hidden[ix].float()),labels[ix])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
        probs=h.phone(hidden.float()).softmax(-1).half()
        print('Training frame phone accuracy',float((probs.argmax(1)==labels).float().mean()),flush=True)
    groups=[torch.where(labels==t)[0] for t in range(h.phone.out_features)]
    groups=[ix for ix in groups if len(ix)>=32]
    opt=torch.optim.Adam((h.profile,h.contrast),lr=.012)
    parent=torch.load(args.parent,weights_only=True)
    for step in range(1,801):
        selected=[groups[i] for i in torch.randperm(len(groups))[:12]]
        ix=torch.stack([g[torch.randint(len(g),(64,))] for g in selected])
        c=native[ix].float().clamp(-8,6)
        raw=power[ix].float()
        change=h.correction(probs[ix].float(),c)
        rendered=raw*(2*(change@h.blend)).exp()
        color=.5*((rendered@h.bank.T).clamp_min(1e-7).log()-rendered.mean(-1,keepdim=True).clamp_min(1e-7).log())
        target_color=target[ix].float().clamp(-8,6)
        # Compare the distribution of color for this sound across readings.
        # Individual recorded frames can have different boundaries and emphasis.
        q=color.clamp(-8,6).sort(1).values
        t=target_color.sort(1).values
        loss=F.smooth_l1_loss(q[:,3:-3],t[:,3:-3],beta=.35)+.12*change.square().mean()
        loss+=.12*h.profile.diff(dim=-1).square().mean()+.08*h.contrast.diff(dim=-1).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step in (200,800):
            atomic_save(dict(parent,phone_tone=h.state_dict(),tone_parent=recipe['parent'],tone_step=step),
                        args.output/f'voice-{step:05d}.pt')
            print(step,loss.item(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','phonemizer','corpus','output'):p.add_argument(name,type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(a)
