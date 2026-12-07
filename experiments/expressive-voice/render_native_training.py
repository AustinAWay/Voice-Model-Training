"""Render a matched native-objective comparison without importing Vocos.

Only CompactDecoder creates new audio. Previous U/I/B WAV controls are copied
byte for byte; recorded spectral inputs and timings remain supplied.
"""
import argparse
import fcntl
import hashlib
import html
import json
from pathlib import Path
import shutil

import soundfile as sf
import torch
from darian_compact_decoder import CompactDecoder
from render_compact_decoder import write_wave

SOURCE_SHA = '8ec6d13de94797e82ca43c769731e08256fcb3a023c1e3c092df2f38397a561f'
CONFIG = dict(channels=128, hidden=256, layers=8)
PARAMETERS = 743298
ORDER = ('U', 'X', 'Y', 'I', 'B')
LABELS = {'U': 'Previous rejected baseline', 'X': 'New mel-only training',
          'Y': 'New complex adversarial training', 'I': 'Earlier hybrid',
          'B': 'All-Vocos reference'}
NATIVE_MEL = dict(sample_rate=24000, n_fft=1024, hop_length=256, n_mels=100,
                  power=1, mel_scale='htk', norm=None, center=True, log_clip=1e-7)
MEL_LOSS = '45*native_HTK_log_amplitude_mel_L1'
GAN_LOSS = ' + G_MP/5 + .1*G_MR/3 + FM_MP/5 + .1*FM_MR/3'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_recipes(states, reference):
    """Validate metadata before constructing models or rendering any waveform."""
    source = reference['models']['U']
    require(source['checkpoint_sha256'] == SOURCE_SHA, 'Unexpected source U checkpoint')
    require(source['parameters'] == PARAMETERS and source['recipe']['decoder_parameters'] == PARAMETERS
            and source['recipe']['model'] == CONFIG, 'Source U must have the same compact architecture')
    fixed = dict(model=CONFIG, decoder_parameters=PARAMETERS, seed=73, batch=4, crop_frames=64,
                 learning_rate=.0005, optimizer_betas=[.8, .9], weight_decay=.01,
                 cpu_threads=4, device='mps', training_readings=881, validation_readings=24,
                 parent_checkpoint_sha256=SOURCE_SHA, parent_updates=source['updates'],
                 parent_lineage_updates=source['updates'] + source['recipe']['parent_lineage_updates'],
                 initialization='parent_weights_optimizer_reset', phase_only=False,
                 input_units='natural log Slaney area-normalized 80-bin mel POWER', sample_rate=24000,
                 hop=256, performer_training=False, teacher_at_training=False, teacher_at_inference=False,
                 full_5m_pipeline=False, warmup_updates=200, warmup='shared linear learning rate',
                 mrd_group_weight=.1, native_mel=NATIVE_MEL,
                 selection='final bounded updates; validation metrics diagnostic only',
                 gradient_diagnostics='model parameters, first 3 and every 25 updates; no dynamic scaling')
    source_files = {'model_source_sha256': 'darian_compact_decoder.py',
                    'trainer_source_sha256': 'fit_darian_compact_decoder.py',
                    'native_objective_sha256': 'darian_vocos_objective.py'}
    common = ('train_annotation_sha256', 'validation_annotation_sha256', 'feature_inventory_sha256',
              'tiny_voca_losses_sha256', 'tiny_voca_train_sha256', 'vocos_discriminators_sha256',
              'vocos_loss_sha256', 'vocos_modules_sha256', 'vocos_config_sha256',
              'torchaudio_version', 'recipe_adaptation')
    for key, saved in states.items():
        require(set(saved) == {'config', 'model', 'step', 'recipe'},
                'Use decoder-only exports without critics, optimizer or RNG state')
        require(saved['config'] == CONFIG, 'Unexpected decoder configuration for ' + key)
        recipe = saved['recipe']
        objective = {'X': 'vocos-mel', 'Y': 'vocos-adversarial'}[key]
        require(recipe['objective'] == recipe['kind'] == objective, 'Unexpected native objective for ' + key)
        require(recipe['loss'] == MEL_LOSS + (GAN_LOSS if key == 'Y' else ''), 'Unexpected loss bundle')
        require(recipe.get('max_decoder_parameters', 800000) == 800000, 'Unexpected decoder budget')
        for field, value in fixed.items():
            require(recipe[field] == value, 'Unexpected fixed training setting: ' + field)
        for field, filename in source_files.items():
            require(recipe[field] == sha(Path(__file__).with_name(filename)), 'Training source changed: ' + filename)
        for field in common:
            require(recipe[field] == states['X']['recipe'][field], 'Matched recipes differ: ' + field)
            if field.endswith('_sha256'):
                require(is_sha(recipe[field]), 'Invalid provenance hash: ' + field)
        for field in ('train_annotation_sha256', 'validation_annotation_sha256', 'feature_inventory_sha256',
                      'tiny_voca_losses_sha256', 'tiny_voca_train_sha256', 'model_source_sha256'):
            require(recipe[field] == source['recipe'][field], 'Source U provenance differs: ' + field)
        require(type(saved['step']) is int and 0 < saved['step'] <= 3000, 'Unexpected additional update count')
    require(states['X']['step'] == states['Y']['step'], 'Compare equal actual additional update counts')
    adversarial = states['Y']['recipe']
    require(adversarial['critics'] == 'official Vocos 5 MPD (2,3,5,7,11) + 3 complex band MRD (2048,1024,512)',
            'Expected complete complex Vocos critic groups')
    require(adversarial['critic_fft_device'] == 'cpu' and adversarial['critic_learning_rate'] == .0005
            and adversarial['critic_device'] in ('cpu', 'mps'), 'Unexpected critic execution recipe')


def load_models(paths, reference, corpus, rows):
    states = {key: torch.load(path, map_location='cpu', weights_only=True) for key, path in paths.items()}
    validate_recipes(states, reference)
    inventories = []
    models, identities = {}, {}
    for key, path in paths.items():
        saved = states[key]
        inventory = json.loads((path.parent/'feature-manifest.json').read_text())
        fingerprint = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
        require(fingerprint == saved['recipe']['feature_inventory_sha256'], 'Feature inventory differs from recipe')
        inventories.append(inventory)
        for split in ('train', 'validation'):
            require(saved['recipe'][split+'_annotation_sha256'] == sha(corpus/'annotations'/f'{split}.jsonl'),
                    'Annotation contents changed')
        model = CompactDecoder(**saved['config']).eval().requires_grad_(False)
        model.load_state_dict(saved['model'], strict=True)
        require(sum(p.numel() for p in model.parameters()) == PARAMETERS, 'Actual parameter count differs')
        models[key] = model
        identities[key] = dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha(path),
                               weight_file_bytes=path.stat().st_size, parameters=PARAMETERS,
                               updates=saved['step'], recipe=saved['recipe'])
    require(inventories[0] == inventories[1], 'Matched feature inventories differ')
    train = [json.loads(line) for line in (corpus/'annotations/train.jsonl').read_text().splitlines()]
    require(len(train) == 881 and len({r['id'] for r in train}) == 881, 'Expected 881 training readings')
    require(not ({r['text_hash'] for r in train} & {r['text_hash'] for r in rows}), 'Train/validation texts overlap')
    require(set(inventories[0]) == {r['path'] for r in train+rows}, 'Inventory does not map the complete corpus')
    for row in rows:
        require(sha(corpus/'features'/row['path']) == inventories[0][row['path']], 'Validation feature contents changed')
    return models, identities


def checked_wave(model, data):
    wave = model(data['mel'][None])
    require(wave.shape == data['wave'][None].shape and bool(torch.isfinite(wave).all()),
            'Decoder produced nonfinite audio or changed recording length')
    return wave


def check_audio(path, frames):
    info = sf.info(path)
    require(info.samplerate == 24000 and info.channels == 1 and info.frames == frames,
            'Audio duration or sample format differs')
    audio, _ = sf.read(path)
    require(bool(torch.isfinite(torch.from_numpy(audio)).all()), 'Nonfinite saved audio')


def main(args):
    torch.set_num_threads(2)
    paths = dict(X=args.mel, Y=args.adversarial)
    tracked = [args.references, *paths.values(), Path(__file__),
               *(Path(__file__).with_name(name) for name in ('darian_compact_decoder.py',
                 'fit_darian_compact_decoder.py', 'darian_vocos_objective.py'))]
    for path in paths.values():
        tracked.append(path.parent/'feature-manifest.json')
    tracked.extend(args.corpus/'annotations'/f'{split}.jsonl' for split in ('train', 'validation'))
    original_hashes = {path: sha(path) for path in tracked}
    reference = json.loads(args.references.read_text())
    rows = [json.loads(line) for line in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    require(len(rows) == 24 and len({r['id'] for r in rows}) == 24, 'Expected 24 unique validation readings')
    models, identities = load_models(paths, reference, args.corpus, rows)
    selected = {item['style'].lower(): item for item in reference['items']}
    require(len(reference['items']) == 3 and set(selected) == {'curious', 'excited', 'sad'},
            'Expected exactly Curious, Excited and Sad controls')
    samples = []
    for style in ('curious', 'excited', 'sad'):
        item = selected[style]
        row = next(r for r in rows if r['id'] == item['annotation_id'])
        feature = args.corpus/'features'/row['path']
        require(sha(feature) == item['feature_sha256'], 'Reference feature identity changed')
        original_hashes[feature] = sha(feature)
        data = torch.load(feature, map_location='cpu', weights_only=True)
        for key in ('U', 'I', 'B'):
            clip = item['clips'][key]
            source = args.references.parent/clip['file']
            require(sha(source) == clip['sha256'], 'Immutable reference audio changed')
            original_hashes[source] = clip['sha256']
            check_audio(source, data['wave'].numel())
        samples.append((item, data))
    require(not args.out.exists(), 'Preserve existing output; choose a fresh subdirectory')
    args.out.mkdir(parents=True)
    report = dict(kind='matched_native_decoder_training', quality='Awaiting human listening review',
                  labels=LABELS, models=identities, source_model=reference['models']['U'],
                  source_checkpoint_sha256=SOURCE_SHA, reference_manifest_sha256=sha(args.references),
                  renderer_source_sha256=sha(__file__), sample_rate=24000,
                  decoder_source_sha256=sha(Path(__file__).with_name('darian_compact_decoder.py')),
                  performer_involved=False, vocos_called_for_new_clips=False, full_5m_pipeline=False,
                  gradient_clip_norm=dict(generator=10,critic=10),
                  timing_benchmark_performed=False, items=[], limitations=[
                      'Recorded spectral features and timing remain supplied; this is reconstruction, not free-running TTS.',
                      'This adapted Vocos-style recipe uses our compact 80-bin power-input generator, 881 local training readings, batch 4, short fine-tuning, warmup 200 and no augmentation.',
                      'It is not a published-recipe replication: upstream uses 1M updates, cosine decay, batch 16 and warmup 0.',
                      'Both arms retain generator gradient-norm clipping at 10; Y also clips critic gradients at 10. This is another adaptation from the pinned configuration.',
                      'Y adds the full five period and three complex band critics with official hinge and feature-matching group means and fixed 0.1 MRD weight. There is no dynamic balancing, angular target or old STFT term in either training loss.',
                      'Critics are training-only and absent from the exported inference weights.',
                      'Equal updates do not imply equal compute. Neither numerical reconstruction loss nor phase diagnostics establish listening quality.',
                      'The three validation readings are development controls, not an independent final evaluation.',
                      'No new latency benchmark or complete 5M-system quality claim is made.'])
    with torch.inference_mode():
        for index, (item, data) in enumerate(samples, 1):
            current = {key: item[key] for key in ('style', 'text', 'annotation_id', 'feature_sha256')}
            current['clips'] = {}
            for key in ORDER:
                dest = args.out/f'{index:02d}-{item["style"].lower()}-{key}.wav'
                if key in models:
                    current['clips'][key] = write_wave(checked_wave(models[key], data), dest)
                else:
                    old = item['clips'][key]
                    shutil.copyfile(args.references.parent/old['file'], dest)
                    require(sha(dest) == old['sha256'], 'Copied reference identity differs')
                    current['clips'][key] = dict(old, file=dest.name)
                check_audio(dest, data['wave'].numel())
            report['items'].append(current)
    source_dir = args.out/'sources'
    source_dir.mkdir()
    report['sources'] = {}
    for path in tracked:
        if path.suffix == '.py':
            dest = source_dir/path.name
            shutil.copyfile(path, dest)
            require(sha(dest) == original_hashes[path], 'Source snapshot identity differs')
            report['sources'][path.name] = dict(file='sources/'+path.name, sha256=sha(dest))
    for path, expected in original_hashes.items():
        require(sha(path) == expected, 'Input checkpoint, source, annotations or reference changed during rendering')
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Same decoder, different training</title><style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:930px;margin:auto;padding:30px 20px 80px}h1{font-size:32px;line-height:1.2}article{background:white;padding:18px;border:1px solid #d4ddd4;border-radius:10px;margin:14px 0}audio{width:100%;display:block;margin-top:12px}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#586260}details{border-top:1px solid #bdc9c0;margin-top:25px;padding-top:18px}summary{cursor:pointer;font-size:24px;font-weight:600}a{color:#265e48}</style><main><p class="small">Darian · matched listening comparison</p><h1>Same decoder, different training</h1><div class="note"><b>Start with Curious U → X → Y → I → B.</b><p>X learns from a new mel reconstruction target. Y uses that same target plus audio critics during training.<br>Both start from U, keep the same 743,298 parameters, and receive the same number of updates.</p></div><p>Listen for word clarity, buzz, breath and voice texture. U is the rejected baseline; I and B are earlier reference clips. No quality improvement is assumed.</p><p class="small">All clips use recorded spectral features and timing. This tests the sound generator.</p>''']
    for index, item in enumerate(report['items']):
        page.append(f'<details {"open" if index == 0 else ""}><summary>{html.escape(item["style"].title())}</summary><p>“{html.escape(item["text"])}”</p>')
        for key in ORDER:
            page.append(f'<article><b>{key}. {LABELS[key]}</b><audio controls preload="none" src="{item["clips"][key]["file"]}"></audio></article>')
        page.append('</details>')
    page.append(f'<details><summary>Training and provenance</summary><p>X and Y each received {identities["X"]["updates"]:,} additional updates from the same U checkpoint. Both use 45 × native HTK 100-bin log-amplitude mel L1 and AdamW, learning rate 0.0005, betas (0.8, 0.9), weight decay 0.01, with 200-update linear warmup. The input remains our original 80-bin power mel.</p>')
    page.extend(f'<p class="small">{html.escape(note)}</p>' for note in report['limitations'])
    page.append('<p><a href="manifest.json">Checkpoint hashes, exact recipes and audio provenance</a></p><p>Source snapshots: ')
    page.append(' · '.join(f'<a href="{value["file"]}">{html.escape(name)}</a>' for name, value in report['sources'].items()))
    page.append('</p></details></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.out/'index.html').write_text('\n'.join(page))
    require(sha(__file__) == report['renderer_source_sha256'], 'Renderer changed while writing output')
    print(json.dumps(dict(out=str(args.out), updates=identities['X']['updates'],
                          parameters=PARAMETERS, wav_files=15)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('mel', 'adversarial', 'references', 'corpus', 'out', 'lock'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)
