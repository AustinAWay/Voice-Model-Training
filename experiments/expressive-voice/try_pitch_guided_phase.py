"""Untrained pitch-coupling ablation; recorded spectral features/timing remain supplied.

Compare deterministic guidance before fitting another decoder. A learned residual
plus adversarial critics is a possible follow-up, not implemented or claimed here.
This experiment is related to NSF/DDSP/HiFTNet, not a claim of new prior art.
"""
import argparse
import fcntl
import hashlib
import html
import json
from pathlib import Path
import shutil
import torch
from tiny_voca.config import Config
from tiny_voca.model import TinyVoca
from tiny_voca.data import continuous_pitch
from darian_compact_decoder import CompactDecoder
from pitch_guided_phase import guided_phase
from render_compact_decoder import write_wave


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    torch.set_num_threads(2)
    weights=torch.load(args.decoder,map_location='cpu',weights_only=True)
    decoder=CompactDecoder(**weights['config']).eval().requires_grad_(False)
    decoder.load_state_dict(weights['model'],strict=True)
    saved=torch.load(args.performer,map_location='cpu',weights_only=True)
    config=Config.from_dict(saved['recipe']['config'])
    performer=TinyVoca(config).eval().requires_grad_(False)
    performer.load_state_dict({k.removeprefix('model.'):v for k,v in saved['system'].items() if k.startswith('model.')},strict=True)
    decoder_sha,performer_sha=sha(args.decoder),sha(args.performer)
    reference=json.loads(args.references.read_text());args.out.mkdir(parents=True,exist_ok=True)
    if reference['parent_sha256']!=decoder_sha or reference['magnitude_fingerprint']!=decoder.magnitude_fingerprint():
        raise ValueError('Reference K/I magnitude provenance differs from the prototype')
    rows=[json.loads(x) for x in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    labels={'K':'Previous trained phase decoder. Robotic baseline.',
       'L':'Pitch clock with recording-derived pitch and voicing.',
       'M':'Same clock with our predicted pitch; recording voicing retained.',
       'N':'Same clock with our predicted pitch and predicted voicing.',
       'I':'Earlier hybrid with our frequency strengths and Vocos phase.'}
    report=dict(training=False,kind='pitch_guided_phase_mechanism_ablation',decoder_sha256=decoder_sha,
       performer_sha256=performer_sha,performer_parameters=sum(p.numel() for p in performer.parameters()),
       decoder_checkpoint_parameters=sum(p.numel() for p in decoder.parameters()),additional_learned_phase_parameters=0,
       magnitude_fingerprint=decoder.magnitude_fingerprint(),
       novelty='Unestablished; pitch excitation and harmonic/noise FFT synthesis have prior art in NSF, DDSP and HiFTNet.',
       prior_art=['https://arxiv.org/abs/1904.12088','https://arxiv.org/abs/2001.04643','https://arxiv.org/abs/2309.09493'],
       phase_mechanism='Continuous integrated F0, band-limited harmonic-plus-noise excitation, source STFT phase plus smooth minimum-phase spectral-envelope phase.',
       seed=73,envelope_cepstrum_coefficients=32,voiced_noise_amplitude=.03,
       labels=labels,limitations=['All spectral features and word durations come from the recording. M/N use only pitch/voicing predictions from the saved performer, not fully free-running speech.',
         'Recording-derived F0 and voicing are estimated, with the same vowel-voicing guard used by the native performer.',
         'Fixed magnitude harmonics reflect the recording pitch. Different predicted F0 can conflict with those harmonics, so M worsening alone does not prove a bad pitch predictor.',
         'This scaffold is untrained; no neural phase residual or adversarial fit has been run.',
         'Phase replacement and inverse STFT do not guarantee that the actual waveform preserves the requested magnitude or F0 exactly.',
         'Finite/nonzero gradients were tested on examples; phase wrapping, harmonic count and voicing choices make the mapping piecewise differentiable.',
         'No full 5M pipeline or research novelty demonstrated. Vocos is not called for L/M/N.'],items=[])
    page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pitch-guided phase trial</title><style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:930px;margin:auto;padding:30px 20px 80px}h1{font-size:32px;line-height:1.2}article{background:white;padding:18px;border:1px solid #d4ddd4;border-radius:10px;margin:14px 0}audio{width:100%;display:block;margin-top:12px}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#586260}details{border-top:1px solid #bdc9c0;margin-top:25px;padding-top:18px}summary{cursor:pointer;font-size:24px;font-weight:600}a{color:#265e48}</style><main><p class="small">Darian · untrained mechanism prototype</p><h1>Can pitch drive a less robotic phase?</h1><div class="note"><p><b>Start with K, L, then I.</b> L uses a continuous pitch clock instead of our learned phase. If L helps, compare M and N to hear what changes when our performer supplies the pitch and voicing.</p></div><p>L, M and N use the same predicted frequency strengths. Only their pitch/voicing controls differ. The phase clock adds no learned parameters and does not call Vocos.</p><p class="small">Recorded spectral features and word timing are supplied in every new clip. This isolates the mechanism before another training run; it is not a completed text-to-speech model.</p>''']
    with torch.inference_mode():
        for idx,item in enumerate(reference['items'],1):
            row=next(r for r in rows if r['id']==item['annotation_id'])
            path=args.corpus/'features'/row['path']
            if sha(path)!=item['feature_sha256']:raise ValueError('Feature identity changed')
            data=torch.load(path,map_location='cpu',weights_only=True)
            tokens=torch.tensor([row['tokens']]);stress=torch.tensor([row['stress']]);length=torch.tensor([len(row['tokens'])])
            speaker=torch.tensor([config.speakers.index(row['speaker'])]);durations=torch.tensor([row['durations']])
            hidden,mask=performer.encode(tokens,stress,length,speaker)
            frames,fmask,frame_lengths=performer.expand(hidden,durations,mask,speaker)
            _,prediction=performer.predict_prosody(frames,fmask)
            vowel=torch.repeat_interleave(performer.vowel_tokens[tokens[0]],durations[0])[None]
            predicted_voicing=((prediction[...,1]>0)|vowel).float()
            predicted_f0=performer.frequency(prediction[...,0])
            pitch,trusted=continuous_pitch(data['prosody'][:,0],data['prosody'][:,1])
            recorded_f0=(config.pitch_reference_hz*pitch.exp()).clamp(config.f0_min,config.f0_max)[None]
            recorded_voicing=torch.maximum(data['prosody'][None,:,1],vowel.float())
            magnitude,_=decoder.spectra(data['mel'][None])
            if int(frame_lengths[0])!=len(data['mel']):raise ValueError('Performer/control frame mismatch')
            conditions={'L':(recorded_f0,recorded_voicing),'M':(predicted_f0,recorded_voicing),'N':(predicted_f0,predicted_voicing)}
            trusted_voiced=trusted.bool()[None] & (data['prosody'][None,:,1]>.5)
            error=(12/torch.log(torch.tensor(2.)))*(predicted_f0.log()-recorded_f0.log()).abs()
            current=dict(style=item['style'],text=item['text'],annotation_id=row['id'],feature_sha256=sha(path),
                         trusted_recording_pitch_frames=int(trusted_voiced.sum()),
                         predicted_pitch_mae_semitones=float(error[trusted_voiced].mean()) if trusted_voiced.any() else None,
                         magnitude_sha256=hashlib.sha256(magnitude.numpy().tobytes()).hexdigest(),clips={})
            for key in ['K','I']:
                c=item['clips'][key];source=args.references.parent/c['file']
                if sha(source)!=c['sha256']:raise ValueError('Reference clip identity changed')
                dest=args.out/f'{idx:02d}-{item["style"]}-{key}.wav';shutil.copyfile(source,dest)
                current['clips'][key]=dict(c,file=dest.name)
            for key,(f0,voicing) in conditions.items():
                phase=guided_phase(magnitude,f0,voicing,seed=73)
                wave=decoder.render(magnitude,phase)
                if wave.shape!=data['wave'][None].shape:raise ValueError('Guided audio length mismatch')
                dest=args.out/f'{idx:02d}-{item["style"]}-{key}.wav'
                current['clips'][key]=write_wave(wave,dest)
            controls=args.out/f'{idx:02d}-{item["style"]}-controls.pt'
            torch.save(dict(recorded_f0=recorded_f0,recorded_voicing=recorded_voicing,
                            predicted_f0=predicted_f0,predicted_voicing=predicted_voicing,trusted_recording_pitch=trusted),controls)
            current['controls_file']=controls.name;current['controls_sha256']=sha(controls)
            page.append(f'<details {"open" if idx==1 else ""}><summary>{html.escape(item["style"].title())}</summary><p>“{html.escape(item["text"])}”</p>')
            for key in ['K','L','M','N','I']:
                page.append(f'<article><b>{key}. {html.escape(labels[key])}</b><audio controls preload="none" src="{current["clips"][key]["file"]}"></audio></article>')
            page.append('</details>');report['items'].append(current)
            print(json.dumps(dict(style=item['style'],frames=len(data['mel']),new_clips=['L','M','N'])),flush=True)
    if sha(args.decoder)!=decoder_sha or sha(args.performer)!=performer_sha:raise ValueError('Model checkpoint changed')
    page.append('''<details><summary>What this trial can tell us</summary><p>If L helps but M gets worse, check pitch accuracy and pitch/spectrum compatibility. The frozen frequency strengths still contain recording-pitch harmonics, so a different predicted pitch can conflict with them. M alone cannot identify predictor quality. If N differs from M, the changed voicing control is involved, including how it interacts with the fixed spectrum. If L remains robotic, this untrained scaffold and its estimated controls are insufficient. That does not rule out learned pitch-conditioned synthesis. The final waveform need not preserve the requested pitch or spectrum exactly after phase replacement and reconstruction.</p><p>This is related to <a href="https://arxiv.org/abs/1904.12088">NSF</a>, <a href="https://arxiv.org/abs/2001.04643">DDSP</a> and <a href="https://arxiv.org/abs/2309.09493">HiFTNet</a>. No novelty claim is made. A trained residual and adversarial training are possible follow-ups, not part of these clips.</p><p><a href="manifest.json">Controls and checkpoint provenance</a></p></details></main><script>document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>''')
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'index.html').write_text('\n'.join(page))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--decoder',type=Path,required=True);p.add_argument('--performer',type=Path,required=True)
    p.add_argument('--references',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lock',type=Path,required=True);args=p.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(args)
