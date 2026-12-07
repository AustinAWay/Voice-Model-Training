"""Compare matched joint-training arms with immutable previous audio controls."""
import argparse
import fcntl
import hashlib
import html
import json
from pathlib import Path
import shutil
import time
import torch
from darian_compact_decoder import CompactDecoder
from render_compact_decoder import write_wave
from tiny_voca.losses import SpectralLoss


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model=CompactDecoder(**saved['config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'],strict=True)
    parameters=sum(p.numel() for p in model.parameters())
    if parameters>800000:raise ValueError('Decoder exceeds experiment budget')
    return model,saved,dict(checkpoint_sha256=sha(path),parameters=parameters,updates=saved['step'],recipe=saved['recipe'])


def main(args):
    torch.set_num_threads(2)
    ref=json.loads(args.references.read_text())
    models={};states={};identities={}
    for key,path in [('S',args.reconstruction),('T',args.adversarial)]:
        models[key],states[key],identities[key]=load(path)
    expected={'S':'joint-reconstruction','T':'joint-adversarial'}
    for key,saved in states.items():
        if saved['recipe'].get('objective')!=expected[key]:raise ValueError('Unexpected training objective')
        if saved['recipe']['parent_checkpoint_sha256']!=ref['checkpoint_sha256']:
            raise ValueError('Joint checkpoint does not descend from the control H')
        if saved['recipe']['validation_annotation_sha256']!=sha(args.corpus/'annotations/validation.jsonl'):
            raise ValueError('Validation annotations changed')
        if saved['recipe']['model_source_sha256']!=sha(Path(__file__).with_name('darian_compact_decoder.py')):
            raise ValueError('Decoder implementation differs from training')
    for field in ['train_annotation_sha256','validation_annotation_sha256','feature_inventory_sha256','seed','batch','crop_frames']:
        if states['S']['recipe'][field]!=states['T']['recipe'][field]:raise ValueError('Paired training recipe mismatch: '+field)
    if states['S']['step']!=states['T']['step']:raise ValueError('Compare equal update counts')
    if states['S']['config']!=states['T']['config']:raise ValueError('Paired model configurations differ')
    inventories=[]
    for key,path in [('S',args.reconstruction),('T',args.adversarial)]:
        inventory=json.loads((path.parent/'feature-manifest.json').read_text())
        fingerprint=hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest()
        if fingerprint!=states[key]['recipe']['feature_inventory_sha256']:
            raise ValueError('Saved feature inventory differs from training recipe')
        inventories.append(inventory)
    if inventories[0]!=inventories[1]:raise ValueError('Paired feature inventories differ')
    rows=[json.loads(s) for s in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    for row in rows:
        if sha(args.corpus/'features'/row['path'])!=inventories[0][row['path']]:
            raise ValueError('Validation feature contents changed')
    args.out.mkdir(parents=True,exist_ok=True)
    labels={'H':'Previous all-ours decoder. Rejected robotic baseline.',
            'S':'Joint training on recording reconstruction losses.',
            'T':'Joint training with audio critics and feature matching.',
            'I':'Earlier hybrid: our magnitude with Vocos phase.',
            'B':'Earlier all-Vocos reference.'}
    report=dict(kind='matched_joint_decoder_training',quality='Awaiting human listening review',
                labels=labels,models=identities,performer_involved=False,
                renderer_source_sha256=sha(__file__),
                decoder_source_sha256=sha(Path(__file__).with_name('darian_compact_decoder.py')),
                vocos_called_for_new_clips=False,full_5m_pipeline=False,items=[],
                limitations=['Recorded features and timings remain supplied; this is decoder reconstruction, not free-running TTS.',
                  'The two arms change the objective bundle; this does not isolate each critic or loss term.',
                  'Short local fine-tunes cannot establish architecture limits or quality equivalence.',
                  'S/T are final fixed-update checkpoints, not chosen by listening or lowest validation loss.',
                  'Validation readings are development data, not an independent final evaluation.',
                  'Training critics are discarded for inference. The complete 5M model is not integrated.'])
    spectral=SpectralLoss(24000)
    with torch.inference_mode():
        for key,model in models.items():
            values=[]
            for row in rows:
                data=torch.load(args.corpus/'features'/row['path'],map_location='cpu',weights_only=True)
                wave=model(data['mel'][None])
                a,b=spectral(wave,data['wave'][None],torch.tensor([len(data['wave'])]))
                values.append([float(a),float(b)])
            identities[key]['validation']=dict(readings=len(values),stft=sum(x[0] for x in values)/len(values),
                                               mel=sum(x[1] for x in values)/len(values))
        for index,item in enumerate(ref['items'],1):
            row=next(r for r in rows if r['id']==item['annotation_id'])
            path=args.corpus/'features'/row['path']
            if sha(path)!=item['feature_sha256']:raise ValueError('Feature source changed')
            data=torch.load(path,map_location='cpu',weights_only=True)
            current=dict(style=item['style'],text=item['text'],annotation_id=row['id'],feature_sha256=sha(path),clips={})
            for key in ('H','I','B'):
                old=item['clips'][key];source=args.references.parent/old['file']
                if sha(source)!=old['sha256']:raise ValueError('Reference audio changed')
                dest=args.out/f'{index:02d}-{item["style"]}-{key}.wav';shutil.copyfile(source,dest)
                current['clips'][key]=dict(old,file=dest.name)
            for key,model in models.items():
                start=time.perf_counter();wave=model(data['mel'][None]);elapsed=time.perf_counter()-start
                if wave.shape!=data['wave'][None].shape:raise ValueError('Generated duration differs')
                dest=args.out/f'{index:02d}-{item["style"]}-{key}.wav'
                current['clips'][key]=write_wave(wave,dest)
                current['clips'][key]['render_seconds']=elapsed
            report['items'].append(current)
    if sha(args.reconstruction)!=identities['S']['checkpoint_sha256'] or sha(args.adversarial)!=identities['T']['checkpoint_sha256']:
        raise ValueError('Checkpoint changed while rendering')
    steps=states['S']['step'];count=identities['T']['parameters']
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Joint decoder training</title><style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:930px;margin:auto;padding:30px 20px 80px}h1{font-size:32px;line-height:1.2}article{background:white;padding:18px;border:1px solid #d4ddd4;border-radius:10px;margin:14px 0}audio{width:100%;display:block;margin-top:12px}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#586260}details{border-top:1px solid #bdc9c0;margin-top:25px;padding-top:18px}summary{cursor:pointer;font-size:24px;font-weight:600}a{color:#265e48}</style><main><p class="small">Darian · matched training experiments</p><h1>Did joint training improve the voice?</h1><div class="note"><b>Start with Curious H → S → T → I.</b><p>H is the old robotic baseline. S and T were trained from that same checkpoint for the same number of updates. Both can change magnitude and phase together. T also received training from audio critics. I is the earlier near-acceptable hybrid.</p></div>''',
          f'<p>S/T each have <b>{count:,} deployed parameters</b> and received {steps:,} new updates. The critics are training-only. S/T run without Vocos.</p>',
          '<p class="small">All clips still use recorded spectral features and timing. This tests the sound generator; the full 5M text-to-speech model is not yet integrated. Lower numerical loss does not establish a better voice.</p>']
    for index,item in enumerate(report['items']):
        page.append(f'<details {"open" if index==0 else ""}><summary>{html.escape(item["style"].title())}</summary><p>“{html.escape(item["text"])}”</p>')
        for key in ('H','S','T','I','B'):
            page.append(f'<article><b>{key}. {labels[key]}</b><audio controls preload="none" src="{item["clips"][key]["file"]}"></audio></article>')
        page.append('</details>')
    diagnosis_path=args.out/'diagnosis.json'
    if diagnosis_path.exists():
        diagnosis=json.loads(diagnosis_path.read_text())
        page.append('<details><summary>Recording phase controls</summary><p>These use information from the original recording and cannot be deployed. O checks the renderer. P/Q test component mixtures; their compatibility can affect the sound.</p>')
        oracle={'O':'Original recording through our Fourier renderer.','P':'Our old magnitude with original recording phase.','Q':'Original recording magnitude with our old phase.'}
        for item in diagnosis['items']:
            if 'clips' not in item:continue
            page.append(f'<h2>{html.escape(item["style"].title())}</h2>')
            for key in ('O','P','Q'):
                clip=item['clips'][key]
                if sha(args.out/clip['file'])!=clip['sha256']:raise ValueError('Diagnostic audio changed')
                page.append(f'<article><b>{key}. {oracle[key]}</b><audio controls preload="none" src="{clip["file"]}"></audio></article>')
        page.append('</details>')
    page.append('<p class="small"><a href="manifest.json">Training and clip provenance</a> · <a href="diagnosis.json">Renderer diagnostics</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(parameters=count,updates=steps,validation={k:v['validation'] for k,v in identities.items()},out=str(args.out))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('reconstruction','adversarial','references','corpus','out','lock'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
