"""Measure level-independent vowel shape with predicted and reference-derived targets."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import pad

from darian_voice import Voice
from darian_vowel_filter import VowelFilter
from darian_vowel_mask import vowel_mask


@torch.inference_mode()
def run(base, out):
    student = base/'student'
    corpus = student/'darian-tiny-voca-wide'
    bundle = student/'darian-pulse-repair/bundle'
    previous = Voice(bundle, cycle_balance=student/'darian-cycle-balance/balance.pt')
    new = Voice(bundle, renderer_weights=out/'renderer.pt')
    renderer = new.model.renderer
    measure = VowelFilter(new.model.config.vocab_size, len(new.model.config.speakers))
    rows = []
    for line in (corpus/'annotations/test.jsonl').read_text().splitlines():
        row = json.loads(line)
        data = torch.load(corpus/'features'/row['path'], weights_only=True)
        tokens, stress, durations = (torch.tensor(row[k]) for k in ('tokens','stress','durations'))
        speaker = torch.tensor([new.model.config.speakers.index(row['speaker'])])
        interior = pad(vowel_mask(row),(512,512)).unfold(0,1024,256).amin(-1)==1

        def shape(wave):
            bands = measure.describe(measure.spectrum(wave).abs().square()[interior])[:,:24]
            return bands-bands.mean(-1, keepdim=True)

        def render(voice):
            with patch.object(voice.model, 'predict_durations', return_value=durations[None]):
                return voice.model.synthesize(tokens[None],stress[None],torch.tensor([len(tokens)]),speaker)[0][0]

        # Inside these windows C contains only the source vowel. Centering the
        # log spectrum removes the constant volume adjustment used in the splice.
        target = shape(data['wave'])
        def error(voice):
            return (shape(render(voice))-target).abs().mean().item()
        baseline, predicted = error(previous), error(new)
        hz = 200*data['prosody'][:,0].exp()
        measured_bands = renderer.analyze(data['wave'],hz)[0]
        with patch.object(renderer,'context',None), patch.object(renderer,'predict',return_value=measured_bands):
            measured = error(new)
        rows.append(dict(id=row['id'],previous=baseline,new=predicted,recording_conditioned=measured))
    means = {key:sum(row[key] for row in rows)/len(rows) for key in ('previous','new','recording_conditioned')}
    (out/'vowel-control.json').write_text(json.dumps(dict(means=means,rows=rows),indent=2)+'\n')
    print(means)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    run(a.base,a.out)
