"""Check input parity, speaker similarity and export renders for the local ASR test."""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from torch.nn.functional import cosine_similarity

from darian_voice import Voice


@torch.inference_mode()
def run(base,work,judge):
    student = base/'student'
    source = Voice(student/'darian-trained-vowels-20261209/bundle',student/'darian-trained-vowels-20261209/vowels.pt')
    direct = Voice(work/'bundle')
    verifier = torch.jit.load(str(judge),map_location='cpu').eval()
    corpus = student/'darian-tiny-voca-wide'
    dest = work/'words'
    dest.mkdir(exist_ok=True)
    items = []
    scores = []
    for line in (corpus/'annotations/test.jsonl').read_text().splitlines():
        row = json.loads(line)
        reference = torch.load(corpus/'features'/row['path'],weights_only=True)['wave']
        match = verifier(reference[None]).flatten()[None]
        captures = []
        pair = []
        for mode,voice in [('vowels',source),('direct',direct)]:
            inputs = []
            def capture(module,args):
                inputs.append(tuple(x.clone() for x in args))
            with voice.model.vocoder.register_forward_pre_hook(capture):
                wave = voice.say(row['text'],row['speaker'],mode)
            captures.append(inputs)
            pair.append(float(cosine_similarity(match, verifier(wave[None]).flatten()[None])))
            key = row['id']+'-'+mode
            items.append({'id':key,'text':row['text']})
            sf.write(dest/(key+'.wav'),wave.numpy(),24000,subtype='FLOAT')
        assert len(captures[0]) == len(captures[1]) > 0
        for left,right in zip(*captures):
            for a,b in zip(left,right,strict=True):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
        scores.append(pair)
    (dest/'list.json').write_text(json.dumps(items))
    result = dict(readings=len(scores),same_renderer_inputs=True,parameters=[source.parameters,direct.parameters],
                  mean_paired_ecapa=torch.tensor(scores).mean(0).tolist(),similarities=scores)
    (work/'parity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['mean_paired_ecapa'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','work','judge'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.base,a.work,a.judge)
