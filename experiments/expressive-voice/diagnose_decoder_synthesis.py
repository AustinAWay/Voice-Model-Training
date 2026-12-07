"""Bounded recording roundtrip and component controls, without Vocos calls."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import torch
from darian_compact_decoder import CompactDecoder
from render_compact_decoder import write_wave


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stft(wave):
    return torch.stft(wave,1024,256,window=torch.hann_window(1024),center=True,
                      pad_mode='constant',return_complex=True)


def consistency(model, logmag, phase):
    requested=torch.polar(logmag.exp(),phase)
    actual=stft(model.render(logmag,phase))
    return float((actual-requested).norm()/requested.norm().clamp_min(1e-8))


def main(args):
    torch.set_num_threads(2)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=CompactDecoder(**state['config']).eval().requires_grad_(False)
    model.load_state_dict(state['model'],strict=True)
    before=sha(args.checkpoint)
    rows=[json.loads(s) for s in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    references=json.loads(args.references.read_text())
    selected={item['annotation_id']:item for item in references['items']}
    args.out.mkdir(parents=True,exist_ok=True)
    result=dict(checkpoint_sha256=before,training=False,vocos_called=False,items=[],
                limitations=['STFT consistency is not a naturalness score.',
                  'Oracle component hybrids can conflict and are not deployable.',
                  'Sign inversion demonstrates phase non-uniqueness, not a measured dataset labeling error.'])
    with torch.inference_mode():
        for row in rows:
            path=args.corpus/'features'/row['path']
            data=torch.load(path,map_location='cpu',weights_only=True)
            original=data['wave'][None]
            recorded=stft(original)
            roundtrip=model.render(recorded.abs().clamp_min(1e-12).log(),recorded.angle())
            delta=float((original-roundtrip).abs().max())
            torch.testing.assert_close(roundtrip,original,atol=2e-6,rtol=2e-5)
            mag,phase=model.spectra(data['mel'][None])
            current=dict(annotation_id=row['id'],roundtrip_max_abs_error=delta,
                         requested_spectrum_relative_inconsistency=consistency(model,mag,phase))
            if row['id'] in selected:
                ref=selected[row['id']]
                if sha(path)!=ref['feature_sha256']:raise ValueError('Feature identity changed')
                current.update(style=ref['style'],text=ref['text'],feature_sha256=sha(path),clips={})
                waves={'O':roundtrip,'P':model.render(mag,recorded.angle()),
                       'Q':model.render(recorded.abs().clamp_min(1e-12).log(),phase)}
                for key,wave in waves.items():
                    current['clips'][key]=write_wave(wave,args.out/f'{ref["style"]}-{key}.wav')
            result['items'].append(current)
        # Both signs have identical mel-power information; their nonzero Fourier
        # coefficients require opposite phases. A deterministic input-only decoder
        # cannot reproduce both exact targets for this same input representation.
        z=recorded; flipped=stft(-original)
        result['sign_inversion_power_max_delta']=float((z.abs().square()-flipped.abs().square()).abs().max())
        strong=z.abs()>z.abs().max()*.01
        result['sign_inversion_mean_phase_target_conflict']=float((1-torch.cos(z.angle()-flipped.angle()))[strong].mean())
        assert result['sign_inversion_power_max_delta']==0
        assert result['sign_inversion_mean_phase_target_conflict']>1.99
    assert sha(args.checkpoint)==before
    result['readings']=len(rows)
    result['roundtrip_max_abs_error']=max(x['roundtrip_max_abs_error'] for x in result['items'])
    result['mean_requested_spectrum_relative_inconsistency']=sum(x['requested_spectrum_relative_inconsistency'] for x in result['items'])/len(rows)
    (args.out/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='items'}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('checkpoint','corpus','references','out','lock'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
