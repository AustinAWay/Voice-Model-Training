"""Isolate the input path to the exact teacher used for the rated 1T clip."""
import argparse
import html
import json
from pathlib import Path

import torch

from matched_decoder import MatchedDecoder
from render_compact_decoder import sha, write_wave


@torch.inference_mode()
def render(base, assets, out):
    from vocos import Vocos

    torch.set_num_threads(2)
    audition = base / 'vocos-audition-20261207'
    experiment = 'matched-voice-long-20261209'
    training = base / 'student' / experiment
    report = json.loads((training / 'result.json').read_text())
    row_id = report['clips']['1']['id']
    corpus = base / 'student/darian-tiny-voca-wide'
    rows = [json.loads(line) for line in (corpus/'annotations/validation.jsonl').read_text().splitlines()]
    row = next(row for row in rows if row['id'] == row_id)
    data = torch.load(corpus/'features'/row['path'], weights_only=True)
    teacher = Vocos.from_hparams(assets/'config.yaml').eval()
    assert sha(assets/'pytorch_model.bin') == report['teacher_sha256']
    teacher.load_state_dict(torch.load(assets/'pytorch_model.bin',weights_only=True))
    teacher.backbone.to('mps')
    teacher.head.out.to('mps')
    adapter = MatchedDecoder().eval()
    assert sha(training/'decoder.pt') == report['checkpoint_sha256']
    adapter.load_state_dict(torch.load(training/'decoder.pt',weights_only=True)['model'])
    wave = data['wave'].reshape(1,-1)
    native = teacher.feature_extractor(wave)
    converted = adapter.convert(data['mel'][None]).transpose(1,2)
    assert native.shape == converted.shape
    def decode(features):
        raw = teacher.head.out(teacher.backbone(features.to('mps'))).cpu().transpose(1,2)
        mag, phase = raw.chunk(2,1)
        return teacher.head.istft(torch.polar(mag.exp().clamp_max(100),phase))
    out.mkdir()
    clips = {}
    for name, sound in [('Recording',wave),('Native',decode(native)),('T',decode(converted))]:
        assert sound.numel() == wave.numel()
        clips[name] = write_wave(sound,out/(name+'.wav'))
    old_t = audition/experiment/'1-T.wav'
    assert clips['T']['sha256'] == sha(old_t) == report['clips']['1']['hashes']['T']
    result = dict(recording_id=row_id, text=row['text'], teacher_sha256=report['teacher_sha256'],
                  same_teacher=True, same_recording=True, reproduced_rated_T=True,
                  input_shape=list(native.shape), mean_absolute_log_feature_difference=float((native-converted).abs().mean()),
                  clips=clips, train_steps=0, verdict='awaiting matched native vs converted listening')
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    cards = ''.join(f'<p><b>{label}</b><br><audio controls src="{key}.wav"></audio></p>'
                    for key,label in [('Recording','Original recording'),('Native','Native · Vocos on its own recording features'),('T','1T · Vocos on our converted recording features')])
    (out/'index.html').write_text('<meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Line 1 input comparison</title><main style="max-width:43rem;margin:3rem auto;font:18px system-ui"><h1>Line 1 input comparison</h1><p>'+html.escape(row['text'])+'</p>'+cards+'</main>')
    print(result['mean_absolute_log_feature_difference'])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('base','assets','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    render(args.base,args.assets,args.out)
