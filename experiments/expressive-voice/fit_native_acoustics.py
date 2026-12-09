"""Fit acoustic heads to native features from real waveforms; score on separate texts."""
import argparse
import fcntl
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from tiny_voca.data import AnnotatedDataset
from vocos import Vocos
from darian_sandbox import SandboxVoice, sha
from matched_decoder import MatchedDecoder
from native_acoustics import NativeHead, add_last_frame, add_pitch, predict_padded


def inputs(voice, item):
    # Use the deployment synthesize path (including voiced vowel handling). Override
    # durations only so the training target and prediction share the recording grid.
    from unittest.mock import patch
    from torch import nn

    class Capture(nn.Module):
        def forward(self, acoustic, f0, lengths, **unused):
            self.frames = add_pitch(acoustic,f0)
            self.hidden = acoustic
            return acoustic.new_zeros((1,1))
    cap = Capture()
    model = voice.model
    tokens = item['tokens'][None]
    with patch.object(model,'vocoder',cap), patch.object(model,'predict_durations',return_value=item['durations'][None]):
        model.synthesize(tokens,item['stress'][None],torch.tensor([tokens.shape[1]]),torch.tensor([item['speaker']]))
    return cap.frames,cap.hidden


def run(base, assets, name):
    torch.manual_seed(692)
    torch.set_num_threads(2)
    out = base/'student'/name
    out.mkdir()
    corpus = base/'student/darian-tiny-voca-wide'
    voice = SandboxVoice(base.parent.parent)
    teacher = Vocos.from_hparams(assets/'config.yaml').eval()
    teacher.requires_grad_(False)
    teacher.load_state_dict(torch.load(assets/'pytorch_model.bin',weights_only=True))
    adapter = MatchedDecoder().eval()
    adapter.load_state_dict(torch.load(base/'student/matched-voice-long-20261209/decoder.pt',weights_only=True)['model'])
    sets = {k:AnnotatedDataset(corpus/'annotations'/f'{k}.jsonl',voice.model.config,
                               acoustic_root=corpus/'features',cache=False,voiced_vowels=True)
            for k in ('train','validation','test')}
    seen = set()
    for ds in sets.values():
        ids = {r['text_hash'] for r in ds.rows}
        assert not seen.intersection(ids)
        seen.update(ids)
    @torch.no_grad()
    def extract(item):
        a,h = inputs(voice,item)
        target = teacher.feature_extractor(item['wave'][None]).transpose(1,2)
        old_text = voice.model.vocoder.head(h)*voice.model.vocoder.scale+voice.model.vocoder.mean
        return (add_last_frame(a)[0],add_last_frame((item['mel'][None]+5)/5)[0],
                target[0],adapter.convert(old_text)[0],adapter.convert(item['mel'][None])[0])
    train = [extract(sets['train'][i])[:3] for i in range(len(sets['train']))]
    validation = [extract(sets['validation'][i]) for i in range(len(sets['validation']))]
    print('Native targets extracted',len(train),flush=True)
    # Replicated context permits every frame, including edges and very short lines,
    # to be sampled without running a convolution across two recordings.
    radius, width = 14,32
    banks = [[],[],[]]
    starts = []
    offset = 0
    for example in train:
        length = len(example[0])
        padded = [F.pad(t.T[None],(radius,radius+width-1),mode='replicate')[0].T for t in example]
        for bank,t in zip(banks,padded):
            bank.append(t.half())
        starts.append(torch.arange(length)+offset)
        offset += len(padded[0])
    sizes = [train[0][0].shape[-1],80]
    del train, padded
    x,z,y = [torch.cat(b).to('mps') for b in banks]
    del banks
    starts = torch.cat(starts)
    nets = [NativeHead(s).to('mps') for s in sizes]
    optimizer = torch.optim.AdamW([p for net in nets for p in net.parameters()],lr=.0006)
    crop = torch.arange(width+2*radius,device='mps')
    best = [float('inf')]*2
    history = []
    labels = ['text','bridge']
    # Score whole lines, with the same endpoint padding used for inference.
    def predict(net,features):
        return predict_padded(net,features[None])[0]
    steps = 8000
    for step in range(1,steps+1):
        idx = starts[torch.randint(len(starts),(12,))].to('mps')[:,None]+crop
        target = y[idx[:,radius:-radius]].float()
        predictions = [net(bank[idx].float())[:,radius:-radius] for bank,net in zip((x,z),nets)]
        def objective(pred):
            error = (pred-target).abs()
            active = torch.sigmoid(target+5)
            return error.mean()+(.6*error*active).mean()+.25*(pred.diff(dim=1)-target.diff(dim=1)).abs().mean()
        loss = sum(objective(p) for p in predictions)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for net in nets for p in net.parameters()],5,error_if_nonfinite=True)
        optimizer.param_groups[0]['lr'] = .00006+.00054*.5*(1+math.cos(math.pi*step/steps))
        optimizer.step()
        if step%1000==0:
            with torch.no_grad():
                scores = [sum((predict(net,row[j].to('mps')).cpu()-row[2]).abs().mean().item()
                              for row in validation)/len(validation) for j,net in enumerate(nets)]
                history.append(dict(step=step,validation=scores))
                print(history[-1],flush=True)
                for j,net in enumerate(nets):
                    if scores[j] < best[j]:
                        best[j] = scores[j]
                        torch.save(dict(model={k:v.cpu() for k,v in net.state_dict().items()},
                                        inputs=sizes[j],step=step),out/(labels[j]+'.pt'))
    for name_,net in zip(labels,nets):
        net.cpu().eval().load_state_dict(torch.load(out/(name_+'.pt'),weights_only=True)['model'])
    scores = []
    with torch.inference_mode():
        for i in range(len(sets['test'])):
            a,b,target,old_text,old_bridge = extract(sets['test'][i])
            choices = (old_text,predict(nets[0],a),old_bridge,predict(nets[1],b))
            scores.append([float((t-target).abs().mean()) for t in choices])
    report = dict(train=len(sets['train']),validation=len(validation),test=len(scores),steps=steps,
                  means=dict(zip(('old_aligned_text','direct_aligned_text','old_recorded_bridge','learned_recorded_bridge'),
                                 torch.tensor(scores).mean(0).tolist())),history=history,
                  test_per_reading=scores,seed=692,manifests={k:v.fingerprint for k,v in sets.items()},
                  teacher_sha256=sha(assets/'pytorch_model.bin'),performer_sha256=sha(voice.performer_path),
                  parameter_counts={k:sum(p.numel() for p in net.parameters()) for k,net in zip(labels,nets)},
                  checkpoint_hashes={k:sha(out/(k+'.pt')) for k in labels},
                  metric='Mean per-reading absolute log-magnitude error over all native bands and frames. Text feature scores use recorded phoneme durations and predicted prosody.')
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['means'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('assets',type=Path)
    parser.add_argument('name')
    args=parser.parse_args()
    with (args.base/'student/compute.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.base,args.assets,args.name)
