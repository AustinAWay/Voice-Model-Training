"""Frozen Fourier-component swaps for human listening. No training.

Both decoders predict the same 1024-point complex spectrum at 256-sample hops.
Use one common inverse STFT and verify it reproduces each native endpoint.
Cross-model spectra need not be fully consistent, so hybrid failure alone does
not prove that a component is intrinsically bad. Borrowed Vocos information is
for diagnosis, not a deployable compact model or a text-performer test.
"""
import argparse
import fcntl
import hashlib
import html
import json
import math
from pathlib import Path
import torch
from darian_compact_decoder import CompactDecoder
from render_compact_decoder import write_wave

LABELS={
 'B':('All Vocos','Vocos frequency strengths + Vocos wave alignment.'),
 'H':('All ours','Our frequency strengths + our wave alignment. This is the same decoder you heard before.'),
 'I':('Ours, borrowing Vocos wave alignment','Our frequency strengths + Vocos phase. Only the phase source changes from H.'),
 'J':('Vocos, borrowing our wave alignment','Vocos frequency strengths + our phase. Only the phase source changes from B.')}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    from vocos import Vocos
    torch.set_num_threads(2)
    student_sha,teacher_sha=sha(args.checkpoint),sha(args.teacher/'pytorch_model.bin')
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    ours=CompactDecoder(**state['config']).eval().requires_grad_(False)
    ours.load_state_dict(state['model'],strict=True)
    teacher=Vocos.from_hparams(args.teacher/'config.yaml').eval().requires_grad_(False)
    teacher.load_state_dict(torch.load(args.teacher/'pytorch_model.bin',map_location='cpu',weights_only=True),strict=True)
    if (teacher.head.istft.n_fft,teacher.head.istft.hop_length,teacher.head.istft.padding)!=(ours.fft,ours.hop,'center'):
        raise ValueError('Decoder Fourier grids do not match')
    reference=json.loads(args.references.read_text())
    rows=[json.loads(x) for x in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    args.out.mkdir(parents=True,exist_ok=True)
    result=dict(kind='crossed_magnitude_phase_listening_test',training=False,checkpoint_sha256=student_sha,
      teacher_sha256=teacher_sha,teacher_config_sha256=sha(args.teacher/'config.yaml'),
      sample_rate=24000,n_fft=1024,hop=256,padding='center',labels=LABELS,
      hypothesis='If I substantially improves H while J degrades B, our predicted phase is a leading cause of the robotic quality. The reverse pattern implicates predicted magnitude. Mixed results require further tests.',
      limitations=['Recorded features only; performer is not tested.','Vocos uses native 100-bin log-magnitude inputs; ours uses its trained 80-bin log-power inputs. Output Fourier grids match.','Magnitude and phase interact; inconsistent cross-model spectra can themselves introduce artifacts. A failed hybrid is not a standalone verdict.','B and the hybrids use Vocos information. Only H is the standalone compact decoder.'],items=[])
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Swap the decoder parts</title><style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:930px;margin:auto;padding:30px 20px 80px}h1{font-size:32px;line-height:1.2}h2{font-size:25px}article{background:white;padding:18px;border:1px solid #d4ddd4;border-radius:10px;margin:14px 0}audio{width:100%;display:block;margin-top:12px}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#586260}.letter{font-weight:bold;display:inline-block;background:#e7eee8;border-radius:5px;padding:2px 10px;margin-right:8px}details{border-top:1px solid #bdc9c0;margin-top:25px;padding-top:18px}summary{cursor:pointer;font-size:24px;font-weight:600}a{color:#265e48}</style><main><p class="small">Darian · frozen component swaps · no new training</p><h1>Which part makes our decoder robotic?</h1><div class="note"><p><b>Start with Curious H, then I.</b> I replaces only our wave alignment with Vocos's. Then compare B and J.</p><p><b>Frequency strengths</b> describe how much sound sits at each frequency. <b>Wave alignment</b>, called phase, determines how those waves line up and join across audio frames. It is not sentence rhythm.</p></div><p>All four clips use the same recording and duration. The two complete decoders are controls. Each hybrid borrows one component.</p>''']
    with torch.inference_mode():
        for idx,item in enumerate(reference['items'],1):
            row=next(r for r in rows if r['id']==item['annotation_id'])
            path=args.corpus/'features'/row['path']
            if sha(path)!=item['feature_sha256']:raise ValueError('Recorded feature identity changed')
            data=torch.load(path,map_location='cpu',weights_only=True)
            original=data['wave'][None]
            ours_mag,ours_phase=ours.spectra(data['mel'][None])
            features=teacher.feature_extractor(original)
            raw=teacher.head.out(teacher.backbone(features)).transpose(1,2)
            teacher_mag,teacher_phase=raw.chunk(2,dim=1)
            teacher_mag=teacher_mag.clamp(max=math.log(100))
            if not (ours_mag.shape==ours_phase.shape==teacher_mag.shape==teacher_phase.shape):
                raise ValueError('Cannot swap differently shaped Fourier grids')
            pairs={'B':(teacher_mag,teacher_phase),'H':(ours_mag,ours_phase),
                   'I':(ours_mag,teacher_phase),'J':(teacher_mag,ours_phase)}
            waves={k:ours.render(*pair) for k,pair in pairs.items()}
            native_teacher=teacher.decode(features);native_ours=ours(data['mel'][None])
            teacher_delta=float((waves['B']-native_teacher).abs().max())
            ours_delta=float((waves['H']-native_ours).abs().max())
            torch.testing.assert_close(waves['B'],native_teacher,atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(waves['H'],native_ours,atol=0,rtol=0)
            if not all(w.shape==original.shape and torch.isfinite(w).all() for w in waves.values()):
                raise ValueError('Invalid comparison waveform')
            current=dict(style=item['style'],text=item['text'],annotation_id=row['id'],feature_sha256=sha(path),
              common_renderer_max_delta={'B':teacher_delta,'H':ours_delta},clips={})
            page.append(f'<details {"open" if idx==1 else ""}><summary>{html.escape(item["style"].title())}</summary><p>“{html.escape(item["text"])}”</p>')
            for k in ['B','H','I','J']:
                p=args.out/f'{idx:02d}-{item["style"]}-{k}.wav'
                current['clips'][k]=write_wave(waves[k],p)
                current['clips'][k]['magnitude_source']='ours' if k in ['H','I'] else 'Vocos'
                current['clips'][k]['phase_source']='ours' if k in ['H','J'] else 'Vocos'
                page.append(f'<article><b><span class="letter">{k}</span>{html.escape(LABELS[k][0])}</b><p class="small">{html.escape(LABELS[k][1])}</p><audio controls preload="none" src="{p.name}"></audio></article>')
            page.append('</details>');result['items'].append(current)
            print(json.dumps(dict(style=item['style'],endpoint_max_delta=current['common_renderer_max_delta'])),flush=True)
    if sha(args.checkpoint)!=student_sha or sha(args.teacher/'pytorch_model.bin')!=teacher_sha:
        raise ValueError('A checkpoint changed during rendering')
    page.append('''<details><summary>How to interpret this</summary><p>If I loses the robotic sound while J gains it, that points toward our phase prediction. If J improves H and I stays poor, that points toward our predicted frequency strengths. If neither or both hybrids improve, the two parts may need to work better together.</p><p>These are diagnostic mixtures. Mixing magnitude and phase from different generators can itself make artifacts, so we will use your feedback to guide the next test rather than declare one part solved.</p><p>These clips use recorded features. They do not test our text performer or prove a complete 5M model.</p><p><a href="manifest.json">Clip provenance and numerical checks</a> · <a href="../our-decoder/">Previous decoder test</a></p></details></main><script>document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>''')
    (args.out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.out/'index.html').write_text('\n'.join(page))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--teacher',type=Path,required=True);p.add_argument('--references',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lock',type=Path,required=True);args=p.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(args)
