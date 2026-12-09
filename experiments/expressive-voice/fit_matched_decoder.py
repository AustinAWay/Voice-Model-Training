"""Distill raw teacher outputs for exactly the same conditioning and frame grid."""
import argparse
import fcntl
import html
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from matched_decoder import MatchedDecoder
from render_compact_decoder import sha, write_wave
from fit_aligned_phase import spectral_error, PulsePhase, context, join_frames
from darian_phase_clock import FrozenMagnitude


def run(base, assets, name, steps, init=None):
    from vocos import Vocos
    from tiny_voca.losses import mel_filterbank
    torch.manual_seed(812)
    torch.set_num_threads(2)
    student = base/'student'
    corpus = student/'darian-tiny-voca-wide'
    out = student/name
    out.mkdir()
    audition = base/'vocos-audition-20261207'
    old = audition/'phase-pulse-aligned-20261209'
    files = {k: corpus/'annotations'/(k+'.jsonl') for k in ('train','validation','test')}
    rows = {k:[json.loads(s) for s in path.read_text().splitlines()] for k,path in files.items()}
    seen = set()
    for split in rows.values():
        hashes = {r['text_hash'] for r in split}
        assert not seen.intersection(hashes)
        seen.update(hashes)
    teacher = Vocos.from_hparams(assets/'config.yaml').eval().requires_grad_(False)
    teacher.load_state_dict(torch.load(assets/'pytorch_model.bin',weights_only=True))
    net = MatchedDecoder()
    net.inverse_bank.copy_(torch.linalg.pinv(mel_filterbank(24000,1024,80).double()).float())
    net.magnitude_bank.copy_(teacher.feature_extractor.mel_spec.mel_scale.fb.T)
    device = 'mps'
    teacher.backbone.to(device)
    teacher.head.out.to(device)
    def load(row):
        return torch.load(corpus/'features'/row['path'],weights_only=True)['mel'][None]
    def pair(mel):
        converted = net.convert(mel)
        return converted, teacher.head.out(teacher.backbone(converted.transpose(1,2).to(device))).cpu()
    # Sample interiors uniformly with their surrounding context. Whole-line evaluation
    # also covers the padded boundaries that the interior objective sees less often.
    inputs, targets, indices = [], [], []
    offset = 0
    length, margin = 80, 20
    with torch.no_grad():
        for row in rows['train']:
            x,y = pair(load(row))
            n = x.shape[1]
            if n < length:
                continue
            inputs.append(x[0].half())
            targets.append(y[0].half())
            indices.append(torch.arange(n-length+1) + offset)
            offset += n
        x = torch.cat(inputs).to(device)
        y = torch.cat(targets).to(device)
        del inputs,targets
        starts = torch.cat(indices)
        sample = y[::32].float()
        net.center.copy_(sample.mean(0).cpu())
        net.scale.copy_(sample.std(0).clamp_min(.15).cpu())
        val_pairs = [pair(load(row)) for row in rows['validation']]
    prior_steps = 0
    if init is not None:
        parent = torch.load(init,weights_only=True)
        net.load_state_dict(parent['model'])
        prior_steps = parent['step']
    net.to(device)
    def loss(raw, actual, refinement):
        mag,p = raw.chunk(2,-1)
        target_mag,target_phase = actual.chunk(2,-1)
        weight = (target_mag-target_mag.amax(-1,keepdim=True)).exp().detach()
        phase_err = p-target_phase
        absolute = (F.smooth_l1_loss(p.contiguous(),target_phase.contiguous(),reduction='none')*(.04+weight)).mean()
        circular = ((1-phase_err.cos()) * weight).sum() / weight.sum().clamp_min(1e-6)
        return F.smooth_l1_loss(mag.contiguous(),target_mag.contiguous()) + 3*absolute + refinement*circular
    def validate():
        with torch.no_grad():
            return sum(loss(net.predict(a.to(device)),b.to(device),1).item() for a,b in val_pairs)/len(val_pairs)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.001)
    history = []
    best = validate() if init is not None else float('inf')
    if init is not None:
        shutil.copyfile(init,out/'decoder.pt')
        history.append(dict(step=prior_steps,validation=best,seconds=0))
    crop = torch.arange(length,device=device)
    start = time.monotonic()
    for step in range(1,steps+1):
        ids = starts[torch.randint(len(starts),(8,))].to(device)[:,None]+crop
        raw = net.predict(x[ids].float())
        refine = min(1.,max(0.,(step-steps*.25)/(steps*.30)))
        if init is not None:
            refine = 1.
        objective = loss(raw[:,margin:-margin],y[ids[:,margin:-margin]].float(),refine)
        optimizer.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        optimizer.param_groups[0]['lr'] = .00015+.00085*.5*(1+math.cos(math.pi*step/steps))
        if init is not None:
            optimizer.param_groups[0]['lr'] = .00004+.00036*.5*(1+math.cos(math.pi*step/steps))
        optimizer.step()
        if step % 1000 == 0 or step==steps:
            score = validate()
            history.append(dict(step=step+prior_steps,validation=score,seconds=time.monotonic()-start))
            print(history[-1],flush=True)
            if score < best:
                best = score
                torch.save(dict(model={k:v.cpu() for k,v in net.state_dict().items()},step=step+prior_steps),out/'decoder.pt')
    net.cpu().eval()
    saved = torch.load(out/'decoder.pt',weights_only=True)
    net.load_state_dict(saved['model'])
    previous = torch.load(student/'phase-pulse-aligned-20261209/decoder.pt',weights_only=True)
    g_phase = PulsePhase().eval()
    g_phase.load_state_dict(previous['phase'])
    g_mag = FrozenMagnitude(previous['magnitude_config'])
    g_mag.load_state_dict(previous['magnitude'])
    page = audition/name
    page.mkdir()
    refs = json.loads((audition/'phase-training-repair-20261209/manifest.json').read_text())['items']
    labels = {r['annotation_id']:i for i,r in enumerate(refs,1)}
    labels[rows['test'][0]['id']] = 4
    report = dict(training_steps=steps+prior_steps,additional_updates=steps,parent_sha256=sha(init) if init else None,selected_step=saved['step'],parameters=sum(p.numel() for p in net.parameters()),
                  training_lines=len(indices),seed=812,teacher_sha256=sha(assets/'pytorch_model.bin'),
                  checkpoint_sha256=sha(out/'decoder.pt'),history=history,manifest_hashes={k:sha(p) for k,p in files.items()},
                  conditioning='Recorded 80-band mel; fixed conversion shared by teacher and student',
                  selection='Lowest measured validation objective; test split evaluated after selection',test=[],clips={})
    sections = []
    with torch.no_grad():
        for row in rows['test']+[r for r in rows['validation'] if r['id'] in labels]:
            mel = load(row)
            converted = net.convert(mel)
            _,raw = pair(mel)
            mag,phase = raw.transpose(1,2).chunk(2,1)
            teacher_wave = teacher.head.istft(torch.polar(mag.exp().clamp_max(100),phase))
            h = net(mel)
            g = join_frames(g_mag(mel)[0].T.exp(),g_phase(context(mel[0])))
            assert h.numel() == g.numel() == teacher_wave.numel()
            if row['split']=='test':
                report['test'].append(dict(id=row['id'],H=spectral_error(h,teacher_wave),G=spectral_error(g,teacher_wave)))
            if row['id'] in labels:
                i = labels[row['id']]
                clips = {}
                for k,w in [('H',h),('T',teacher_wave),('G',g)]:
                    path = page/f'{i}-{k}.wav'
                    if i < 4 and k=='G':
                        shutil.copyfile(old/path.name,path)
                    else:
                        write_wave(w,path)
                    clips[k] = sha(path)
                report['clips'][i]=dict(id=row['id'],hashes=clips)
                sections.append((i,f'<h2>Line {i}</h2><p>{html.escape(row["text"])}</p>'+''.join(
                    f'<p>{i}{k} · {label}<br><audio controls src="{i}-{k}.wav"></audio></p>'
                    for k,label in [('H','New compact decoder'),('T','Vocos training target'),('G','Previous decoder')])))
    report['mean_test_teacher_error']={k:sum(r[k] for r in report['test'])/len(report['test']) for k in ('H','G')}
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    (page/'index.html').write_text('<meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Compact decoder listening test</title><main style="max-width:42rem;margin:3rem auto;font:18px system-ui"><h1>Compact decoder listening test</h1><p>All clips use features from the same recording. Line 4 is from the test split.</p>'+''.join(s for _,s in sorted(sections))+'</main>')
    print(report['mean_test_teacher_error'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('assets',type=Path)
    parser.add_argument('name')
    parser.add_argument('--steps',type=int,default=6000)
    parser.add_argument('--init',type=Path)
    args = parser.parse_args()
    with (args.base/'student/compute.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.base,args.assets,args.name,args.steps,args.init)
