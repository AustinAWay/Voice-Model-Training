"""Compare the phase-only candidate with immutable H/I/B controls. No Vocos import."""
import argparse
import fcntl
import hashlib
import html
import json
from pathlib import Path
import shutil
import torch
from darian_compact_decoder import CompactDecoder
from render_compact_decoder import write_wave


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    m=CompactDecoder(**state['config']).eval().requires_grad_(False)
    m.load_state_dict(state['model'],strict=True)
    return m,state


def main(args):
    torch.set_num_threads(2)
    parent,_=load(args.parent);candidate,state=load(args.candidate)
    if parent.magnitude_fingerprint()!=candidate.magnitude_fingerprint():
        raise ValueError('Frequency-strength weights differ from the H parent')
    reference=json.loads(args.references.read_text())
    if sha(args.parent)!=reference['checkpoint_sha256']:
        raise ValueError('H reference uses a different parent checkpoint')
    rows=[json.loads(x) for x in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    checks=[]
    with torch.inference_mode():
        for row in rows:
            data=torch.load(args.corpus/'features'/row['path'],map_location='cpu',weights_only=True)
            old_mag,_=parent.spectra(data['mel'][None]);new_mag,_=candidate.spectra(data['mel'][None])
            if not torch.equal(old_mag,new_mag):
                raise ValueError('Frequency-strength predictions changed on validation data')
            checks.append(row['id'])
    args.out.mkdir(parents=True,exist_ok=True)
    count=sum(p.numel() for p in candidate.parameters())
    result=dict(kind='phase_only_listening_comparison',checkpoint_sha256=sha(args.candidate),parent_sha256=sha(args.parent),
       phase_updates=state['step'],parent_lineage_updates=state['recipe']['parent_lineage_updates'],decoder_parameters=count,
       magnitude_fingerprint=candidate.magnitude_fingerprint(),validation_magnitudes_bit_identical=len(checks),
       vocos_called_for_candidate_inference=False,performer_involved=False,full_5m_pipeline=False,
       quality='Awaiting human listening review',items=[])
    labels={'B':'All Vocos reference','H':'Previous all-ours decoder. The robotic baseline.',
            'I':'Previous hybrid. Our frequency strengths with Vocos phase.',
            'K':'New all-ours decoder. Same frequency predictions; trained phase path.'}
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Phase-only voice candidate</title><style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:920px;margin:auto;padding:30px 20px 80px}h1{font-size:32px;line-height:1.2}article{background:white;padding:18px;border:1px solid #d4ddd4;border-radius:10px;margin:14px 0}audio{width:100%;display:block;margin-top:12px}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#586260}details{border-top:1px solid #bdc9c0;margin-top:25px;padding-top:18px}summary{cursor:pointer;font-size:24px;font-weight:600}a{color:#265e48}</style><main><p class="small">Darian · phase-only training candidate</p><h1>Did training our phase path reduce the robot sound?</h1><div class="note"><b>Compare H, then K, then I.</b> K is our new standalone decoder. Its frequency-strength predictions are exactly the same as H. Only its phase path was trained.</div>''',
       f'<p>The new decoder has {count:,} parameters and received {state["step"]:,} phase-only updates. B, H and I are the exact previous listening files. Playback levels are matched.</p>',
       '<p>This tests recorded-feature reconstruction. The text performer is not involved. Tell me whether K is closer to H or I, and what still sounds wrong.</p>']
    with torch.inference_mode():
        for idx,item in enumerate(reference['items'],1):
            row=next(r for r in rows if r['id']==item['annotation_id'])
            source=args.corpus/'features'/row['path']
            if sha(source)!=item['feature_sha256']:raise ValueError('Feature identity changed')
            data=torch.load(source,map_location='cpu',weights_only=True)
            wave=candidate(data['mel'][None])
            if wave.numel()!=len(data['wave']):raise ValueError('Candidate audio has wrong length')
            current=dict(style=item['style'],text=item['text'],annotation_id=row['id'],feature_sha256=sha(source),clips={})
            for key in ['B','H','I']:
                clip=item['clips'][key];p=args.references.parent/clip['file']
                if sha(p)!=clip['sha256']:raise ValueError('Reference identity changed')
                dest=args.out/f'{idx:02d}-{item["style"]}-{key}.wav';shutil.copyfile(p,dest)
                current['clips'][key]=dict(clip,file=dest.name)
            dest=args.out/f'{idx:02d}-{item["style"]}-K.wav'
            current['clips']['K']=write_wave(wave,dest)
            page.append(f'<details {"open" if idx==1 else ""}><summary>{html.escape(item["style"].title())}</summary><p>“{html.escape(item["text"])}”</p>')
            for key in ['H','K','I','B']:
                clip=current['clips'][key]
                page.append(f'<article><b>{key}. {html.escape(labels[key])}</b><audio controls preload="none" src="{clip["file"]}"></audio></article>')
            page.append('</details>');result['items'].append(current)
    page.append('<p class="small">K runs without Vocos. I and B remain borrowed references. This is not yet the full 5M text-to-speech pipeline. <a href="manifest.json">Checkpoint and validation proof</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out),parameters=count,phase_updates=state['step'],unchanged_validation_magnitudes=len(checks))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--references',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lock',type=Path,required=True);args=p.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(args)
