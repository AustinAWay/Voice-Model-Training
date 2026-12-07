"""Uniform integer-width expansion with cancelling outgoing-weight noise.

Inspired by Net2WiderNet (1511.05641). Equal replication of every channel keeps
LayerNorm statistics, unlike unequal unit replication. Noise sums to zero over
identical input replicas, preserving the initial function up to roundoff while
allowing replicas to receive different gradients. Optimizer dynamics still change.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import torch
from darian_compact_decoder import CompactDecoder
from tiny_voca.train import atomic_save


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def widen_decoder(parent, factor, seed=73, noise_fraction=.01):
    if factor not in (2,3):raise ValueError('Expected uniform width multiplier2 or3')
    if parent.phase_adapter is not None:raise ValueError('Phase-adapter widening is not supported')
    if not 0<noise_fraction<=.1:raise ValueError('Expected small positive symmetry-breaking noise')
    c=parent.config
    with torch.random.fork_rng(devices=[]):
        wider=CompactDecoder(channels=c['channels']*factor,hidden=c['hidden']*factor,layers=c['layers'])
    rng=torch.Generator().manual_seed(seed)

    def linear(weight, repeat_output):
        rows=weight.shape[0]*(factor if repeat_output else 1)
        value=weight.repeat(factor if repeat_output else 1,factor)/factor
        # At initialization all input replicas agree, so the added columns cancel.
        noise=torch.randn(rows,factor-1,weight.shape[1],generator=rng,dtype=weight.dtype)
        noise=noise*(noise_fraction*weight.std(unbiased=False)/factor)
        noise=torch.cat((noise,-noise.sum(1,keepdim=True)),dim=1).reshape_as(value)
        return value+noise

    with torch.no_grad():
        old=parent.state_dict();new=wider.state_dict()
        for name,value in old.items():
            value=value.detach().cpu()
            if name=='input.weight':copied=value.repeat(factor,1,1)
            elif name=='output.weight':copied=linear(value,False)
            elif name.endswith('.expand.weight') or name.endswith('.project.weight'):
                copied=linear(value,True)
            elif name.endswith('.temporal.weight'):copied=value.repeat(factor,1,1)
            elif name=='output.bias':copied=value.clone()
            elif value.ndim==1:copied=value.repeat(factor)
            else:raise ValueError('Unsupported decoder parameter '+name)
            if copied.shape!=new[name].shape:raise ValueError('Widened tensor shape mismatch: '+name)
            new[name].copy_(copied)
        wider.load_state_dict(new,strict=True)
    return wider


def main(args):
    torch.set_num_threads(2)
    if args.out.exists() or args.out.with_suffix('.json').exists():
        raise ValueError('Preserve previous initializer and sidecar; choose a fresh output path')
    if shutil.disk_usage(args.out.parent).free<5*1024**3:raise RuntimeError('Less than5GiB free')
    saved=torch.load(args.parent,map_location='cpu',weights_only=True)
    parent=CompactDecoder(**saved['config']).eval();parent.load_state_dict(saved['model'],strict=True)
    initial_hash=sha(args.parent)
    wider=widen_decoder(parent,args.factor).eval()
    inventory=json.loads((args.parent.parent/'feature-manifest.json').read_text())
    fingerprint=hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest()
    if fingerprint!=saved['recipe']['feature_inventory_sha256']:raise ValueError('Saved input inventory differs')
    rows=[json.loads(s) for s in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    if sha(args.corpus/'annotations/validation.jsonl')!=saved['recipe']['validation_annotation_sha256']:
        raise ValueError('Validation annotations changed')
    checks=[]
    with torch.inference_mode():
        for row in rows:
            path=args.corpus/'features'/row['path']
            if sha(path)!=inventory[row['path']]:raise ValueError('Validation input changed')
            data=torch.load(path,map_location='cpu',weights_only=True);x=data['mel'][None]
            mag,phase=parent.spectra(x);wm,wp=wider.spectra(x)
            before=parent.render(mag,phase);after=wider.render(wm,wp)
            torch.testing.assert_close(wm,mag,atol=5e-5,rtol=1e-5)
            # Triple-width float32 sums can accumulate about7e-5 radians of
            # roundoff; the same stored weights agree within2e-7 in float64.
            torch.testing.assert_close(wp,phase,atol=1e-4,rtol=1e-5)
            torch.testing.assert_close(after,before,atol=2e-5,rtol=2e-4)
            relative=float((after-before).norm()/before.norm().clamp_min(1e-8))
            if relative>1e-5:raise ValueError('Widening changed the initial waveform beyond numerical tolerance')
            checks.append(dict(annotation_id=row['id'],wave_max_abs_delta=float((after-before).abs().max()),
                               wave_relative_L2_delta=relative,magnitude_max_abs_delta=float((wm-mag).abs().max()),phase_max_abs_delta=float((wp-phase).abs().max())))
    assert sha(args.parent)==initial_hash
    metadata=dict(method='uniform integer Net2Wider-style replication with cancelling outgoing-column noise',
                  source_checkpoint_sha256=initial_hash,factor=args.factor,noise_fraction=.01,seed=73,
                  source_parameters=sum(p.numel() for p in parent.parameters()),
                  target_parameters=sum(p.numel() for p in wider.parameters()),
                  source_code_sha256=sha(__file__),checks=checks,
                  limitations='Near-equal initial behavior does not make optimization dynamics identical; Adam and wider parameterization can change effective learning rates.',
                  prior_art='https://arxiv.org/abs/1511.05641')
    recipe=dict(saved['recipe'],model=wider.config,decoder_parameters=metadata['target_parameters'],
                widening=metadata,initialization='uniform_width_expansion_no_training')
    atomic_save(dict(config=wider.config,model=wider.state_dict(),step=saved['step'],recipe=recipe),args.out)
    args.out.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k!='checks'},sort_keys=True))
    print('Verified initial waveform preservation on',len(checks),'validation readings.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','corpus','out','lock'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--factor',type=int,choices=(2,3),required=True);args=p.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(args)
