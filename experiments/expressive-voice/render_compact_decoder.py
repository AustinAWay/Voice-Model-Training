"""Create a held-out listening comparison. No Vocos imports or model calls.

A/B/C are immutable reference WAVs from the preceding listening test. H uses
only our CompactDecoder and the recorded 80-bin power features. It does not yet
test text-to-speech or a complete 5M pipeline.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import time
import soundfile as sf
import torch
from darian_compact_decoder import CompactDecoder


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_wave(wave,path):
    x=wave.flatten().float()
    if not torch.isfinite(x).all() or x.numel()<1024:
        raise ValueError('Invalid generated waveform')
    energy=x.unfold(0,480,240).square().mean(-1)
    active=energy[energy>10**(-4.5)]
    rms=float((active.mean() if len(active) else x.square().mean()).sqrt())
    peak=float(x.abs().max());gain=min(10**(-23/20)/max(rms,1e-8),.95/max(peak,1e-8))
    sf.write(path,(x*gain).numpy(),24000,subtype='PCM_16')
    return dict(file=path.name,sha256=sha(path),seconds=len(x)/24000,raw_peak=peak,gain=gain)


def main(args):
    torch.set_num_threads(2)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    m=CompactDecoder(**state['config']).eval();m.load_state_dict(state['model'],strict=True)
    reference=json.loads(args.references.read_text());args.out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(x) for x in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    labels={'A':'Original human recording','B':'Frozen Vocos reference',
            'C':'Recorded features through the earlier conversion and Vocos',
            'H':'Our compact decoder. Recorded features; no Vocos at inference.'}
    result=dict(kind='decoder_only_recorded_feature_reconstruction',checkpoint=str(args.checkpoint),
                checkpoint_sha256=sha(args.checkpoint),step=state['step'],parent_updates=state['recipe'].get('parent_updates',0),decoder_parameters=sum(p.numel() for p in m.parameters()),
                performer_involved=False,vocos_called_at_inference=False,full_5m_pipeline=False,
                quality='Awaiting Austin listening review',labels=labels,items=[])
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Our compact decoder</title><style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:900px;margin:auto;padding:30px 20px 80px}h1{font-size:32px}h2{font-size:25px}article{background:white;padding:18px;border:1px solid #d4ddd4;border-radius:10px;margin:14px 0}audio{width:100%;display:block;margin-top:12px}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#586260}section{border-top:1px solid #bdc9c0;margin-top:30px}a{color:#265e48}</style><main><p class="small">Darian · decoder milestone 1</p><h1>Our own compact sound generator</h1>''',
          f'<div class="note"><b>Compare H with B and C.</b> H uses our {result["decoder_parameters"]:,}-parameter decoder. Vocos is absent from H\'s inference path.</div>',
          f'<p>This is a first candidate after {state["step"]:,} updates in the corrected fit. It uses recorded features to test the decoder in isolation. Our text performer is not involved, and the complete 5M pipeline has not been built.</p>',
          '<p>Reply with the reading and letter, as before. For H, describe buzz, word clarity, breath, voice texture, and whether it sounds close to B or C.</p>']
    with torch.inference_mode():
        for idx,item in enumerate(reference['items'],1):
            row=next(r for r in rows if r['id']==item['annotation_id'])
            data=torch.load(args.corpus/'features'/row['path'],map_location='cpu',weights_only=True)
            start=time.perf_counter();wave=m(data['mel'][None]);elapsed=time.perf_counter()-start
            if wave.numel()!=len(data['wave']):raise ValueError('Generated and recorded lengths differ')
            current=dict(style=item['style'],text=item['text'],annotation_id=row['id'],feature_sha256=sha(args.corpus/'features'/row['path']),clips={})
            page.append(f'<section><h2>{html.escape(item["style"].title())}</h2><p>“{html.escape(item["text"])}”</p>')
            for key in ['A','B','C']:
                clip=item['clips'][key];source=args.references.parent/clip['file']
                if sha(source)!=clip['sha256']:raise ValueError('Reference WAV identity changed')
                dest=args.out/f'{idx:02d}-{item["style"]}-{key}.wav';shutil.copyfile(source,dest)
                current['clips'][key]=dict(clip,file=dest.name)
            p=args.out/f'{idx:02d}-{item["style"]}-H.wav'
            current['clips']['H']=write_wave(wave,p)
            current['clips']['H']['render_seconds']=elapsed
            for key,clip in current['clips'].items():
                page.append(f'<article><b>{key}. {html.escape(labels[key])}</b><audio controls preload="none" src="{clip["file"]}"></audio></article>')
            page.append('</section>');result['items'].append(current)
    page.append('<p class="small"><a href="manifest.json">Checkpoint and clip provenance</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out),checkpoint_sha256=result['checkpoint_sha256'],step=state['step'],parameters=result['decoder_parameters'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--references',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
