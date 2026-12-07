"""Separate text acoustic prediction from the accepted decoder with oracle controls.

Recorded and predicted log mel power are [1,T,80]. Controlled hybrids replace
only the per-frame total mel power or normalized frequency shape. No training.
"""
import argparse
import fcntl
import html
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import soundfile as sf
import torch
from tiny_voca.data import AnnotatedDataset
from tiny_voca.text import phonemize
from darian_sandbox import SandboxVoice, sha
from render_compact_decoder import write_wave


LABELS = {
    '13': 'Recorded features → accepted decoder 10',
    '14': 'Predicted features, with recorded timing, pitch, voicing and energy',
    '18': 'Recorded timing only; pitch, voicing, energy and sound features predicted',
    '17': 'Fully predicted from text, exactly as in the sandbox',
    '15': 'Clip 14 with only total mel power per frame corrected',
    '16': 'Clip 14 with only normalized frequency shape corrected',
}


def level_shape_controls(recorded, predicted):
    if recorded.shape != predicted.shape or recorded.ndim != 3 or recorded.shape[-1] != 80:
        raise ValueError('Require matching log-power features [batch,frames,80]')
    rlevel = torch.logsumexp(recorded, -1, keepdim=True)
    plevel = torch.logsumexp(predicted, -1, keepdim=True)
    return predicted-plevel+rlevel, recorded-rlevel+plevel


def main(args):
    torch.set_num_threads(2)
    if args.out.exists():
        raise ValueError('Preserve previous outputs')
    voice = SandboxVoice(args.root)
    model = voice.model
    corpus = args.root/'outputs/expressive-voice/student/darian-tiny-voca-wide'
    dataset = AnnotatedDataset(corpus/'annotations/validation.jsonl', model.config,
                               acoustic_root=corpus/'features', cache=False, voiced_vowels=True)
    index = next(i for i, row in enumerate(dataset.rows) if row['id'] == 'six-73ad788e6a2ee721-curious')
    row, item = dataset.rows[index], dataset[index]
    original_feature = corpus/'features'/row['path']
    before = sha(original_feature)
    raw = torch.load(original_feature, map_location='cpu', weights_only=True)
    torch.testing.assert_close(item['prosody'][:, 2],
                               (raw['prosody'][:, 2]-model.config.energy_mean)/model.config.energy_scale)
    if list(phonemize(row['text']).ids) != row['tokens']:
        raise ValueError('Pronunciation does not reproduce annotated tokens')
    tokens, stress = item['tokens'][None], item['stress'][None]
    lengths = torch.tensor([tokens.shape[1]])
    speaker = torch.tensor([model.config.speakers.index(row['speaker'])])
    captured = []
    hook = model.vocoder.register_forward_pre_hook(lambda _module, inputs: captured.append(inputs))
    original_prosody = model.predict_prosody
    def recorded_prosody(frames, mask):
        hidden, _ = original_prosody(frames, mask)
        return hidden, item['prosody'][None].clone()
    with torch.inference_mode():
        try:
            with patch.object(model, 'predict_durations', return_value=item['durations'][None]), \
                 patch.object(model, 'predict_prosody', side_effect=recorded_prosody):
                oracle_wave, sizes, _ = model.synthesize(tokens, stress, lengths, speaker, seed=73)
        finally:
            hook.remove()
        acoustic, supplied_f0 = captured[0][:2]
        torch.testing.assert_close(supplied_f0, model.frequency(item['prosody'][None, :, 0]))
        predicted = model.vocoder.head(acoustic)*model.vocoder.scale+model.vocoder.mean
        recorded = item['mel'][None]
        fixed_level, fixed_shape = level_shape_controls(recorded, predicted)
        with patch.object(model, 'predict_durations', return_value=item['durations'][None]):
            timing_wave, _, _ = model.synthesize(tokens, stress, lengths, speaker, seed=73)
        waves = {'13': model.vocoder.decoder(recorded), '14': oracle_wave,
                 '18': timing_wave,
                 '15': model.vocoder.decoder(fixed_level), '16': model.vocoder.decoder(fixed_shape),
                 '17': voice.generate(row['text'], row['speaker'], '10')[0][None]}
        torch.testing.assert_close(model.vocoder.decoder(predicted), oracle_wave, atol=0, rtol=0)
    assert sha(original_feature) == before
    args.out.mkdir(parents=True)
    report = dict(kind='text_acoustic_bridge_oracle_interventions', training=False,
                  annotation_id=row['id'], text=row['text'], style=row['speaker'],
                  performer_sha256=voice.setup['performer_checkpoint_sha256'],
                  decoder_sha256=voice.decoder_hashes['10'], feature_sha256=before,
                  labels=LABELS, clips={},
                  normalized_energy_matches_dataset=True, pitch_cleanup='AnnotatedDataset.continuous_pitch',
                  recorded_pitch_was_supplied_to_original_vocoder_interface=True,
                  new_vocoder_uses_explicit_f0=False,
                  head_units_verified_against_training='head_output * mel_scale + mel_mean',
                  limitations=['Only the exact Curious development sentence is tested.',
                               '13uses recording-derived features;14uses recording-derived timing/prosody;15and16borrow recording feature components.',
                               'These are diagnostic interventions, not deployable fixes or proof that every upstream component is bad.',
                               'Total mel power means sum of power across the80bands, not waveform RMS.'])
    for key, wave in waves.items():
        report['clips'][key] = write_wave(wave, args.out/f'clip-{key}.wav')
        info = sf.info(args.out/f'clip-{key}.wav')
        assert info.samplerate == 24000 and info.channels == 1
    assert len({waves[k].shape[-1] for k in ('13','14','15','16','18')}) == 1
    reference = args.root/'outputs/expressive-voice/vocos-audition-20261207/causal-investigation/listen/clip-10.wav'
    a, _ = sf.read(reference); b, _ = sf.read(args.out/'clip-13.wav')
    maximum = float(torch.from_numpy(a-b).abs().max())
    if maximum > 2/32768:
        raise ValueError('Recorded-feature endpoint no longer reproduces the accepted clip')
    report['accepted_clip10_reproduction_max_PCM_delta'] = maximum
    report['feature_errors'] = dict(mean_abs_log_power=float((predicted-recorded).abs().mean()),
                                   mean_abs_db=float((predicted-recorded).abs().mean()*10/torch.log(torch.tensor(10.))),
                                   shape_only_mean_abs_log_power=float(((predicted-torch.logsumexp(predicted,-1,keepdim=True))-(recorded-torch.logsumexp(recorded,-1,keepdim=True))).abs().mean()),
                                   predicted_temporal_std=float(predicted.std(1).mean()),
                                   recorded_temporal_std=float(recorded.std(1).mean()))
    sources = args.out/'sources'
    sources.mkdir()
    for name in ('diagnose_text_bridge.py','darian_sandbox.py','darian_compact_decoder.py','render_compact_decoder.py'):
        shutil.copyfile(Path(__file__).with_name(name), sources/name)
    report['sources'] = {p.name: sha(p) for p in sources.iterdir()}
    (args.out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Where typed text breaks</title><style>body{font:18px/1.5 'Avenir Next',sans-serif;background:#f7f6ef;color:#172a28;margin:0}main{max-width:850px;margin:auto;padding:30px 20px 70px}h1{font:normal 40px Georgia,serif}article{background:white;padding:18px;border:1px solid #c5cec6;border-radius:8px;margin:20px 0}audio{width:100%;margin-top:12px}small{color:#52645e}a{color:#17584c}</style><main><h1>Where typed text breaks</h1><p>Start with 13 and 14. The exact same accepted decoder is used throughout. Clip 13 reproduces the good recorded-feature control. Clip 14 gets correct recorded timing and prosody, but its sound features still come from the text model.</p><p>If 14 is bad while 13 is good, the acoustic prediction and mel head are still a problem even with correct timing and prosody. If 14 is good but 18 is bad, predicted prosody matters. If 18 is good but 17 is bad, predicted timing matters.</p><p>Clips 15 and 16 then separate overall feature power from frequency shape. These are recording-assisted diagnostic repairs, not production fixes.</p>''']
    for key, label in LABELS.items():
        page.append(f'<article><b>Clip {key}</b><p>{html.escape(label)}</p><audio controls preload="metadata" src="clip-{key}.wav"></audio></article>')
    page.append('<p><a href="manifest.json">Exact controls and measurements</a> · <a href="http://127.0.0.1:18790/">Text sandbox</a></p></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'index.html').write_text('\n'.join(page))
    print(json.dumps(dict(out=str(args.out), feature_errors=report['feature_errors'], control_max_delta=maximum)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with (args.root/'outputs/expressive-voice/student/compute.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)
