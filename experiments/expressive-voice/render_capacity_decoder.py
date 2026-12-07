"""Render matched decoder capacity trials and a decoder-only CPU benchmark."""
import argparse
import fcntl
import hashlib
import html
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time

import soundfile as sf
import torch
from darian_compact_decoder import CompactDecoder
from render_compact_decoder import write_wave

SOURCE_SHA = 'fa5334597802e471cf455d6bd6fcfa4a09ab413a7d8cc4b012228f3b2d8feee3'
ARMS = {'U': (743298, 800000, 1), 'V': (2534146, 3000000, 2), 'W': (5373570, 6000000, 3)}
ORDER = ('S', 'U', 'V', 'W', 'I', 'B')
LABELS = {'S': 'Previous decoder · still robotic', 'U': 'Continued training · 0.74M parameters',
          'V': 'Larger decoder · 2.53M parameters', 'W': 'Larger decoder · 5.37M parameters',
          'I': 'Earlier near-acceptable hybrid', 'B': 'All-Vocos reference'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_wave(model, data):
    wave = model(data['mel'][None])
    if wave.shape != data['wave'][None].shape or not torch.isfinite(wave).all():
        raise ValueError('Decoder produced nonfinite audio or changed the recording length')
    return wave


def load_models(paths, reference, corpus, rows):
    if reference['models']['S']['checkpoint_sha256'] != SOURCE_SHA:
        raise ValueError('Previous comparison does not contain the expected source S')
    models, identities, states, inventories = {}, {}, {}, []
    implementation_sha = sha(Path(__file__).with_name('darian_compact_decoder.py'))
    for key, path in paths.items():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model = CompactDecoder(**saved['config']).eval().requires_grad_(False)
        model.load_state_dict(saved['model'], strict=True)
        recipe = saved['recipe']
        count, budget, factor = ARMS[key]
        actual = sum(p.numel() for p in model.parameters())
        if actual != count or recipe['decoder_parameters'] != count:
            raise ValueError('Unexpected actual parameter count for ' + key)
        if recipe.get('max_decoder_parameters', 800000) != budget or actual > budget:
            raise ValueError('Unexpected parameter budget for ' + key)
        expected_config = dict(channels=128*factor, hidden=256*factor, layers=8)
        if saved['config'] != expected_config or recipe['model'] != expected_config:
            raise ValueError('Unexpected model configuration for ' + key)
        if recipe['objective'] != 'joint-reconstruction' or recipe['kind'] != 'joint-reconstruction':
            raise ValueError('Expected reconstruction-only joint training')
        if recipe['model_source_sha256'] != implementation_sha:
            raise ValueError('Decoder implementation differs from training')
        for split in ('train', 'validation'):
            if recipe[split+'_annotation_sha256'] != sha(corpus/'annotations'/f'{split}.jsonl'):
                raise ValueError('Annotation contents changed')
        if factor == 1:
            if recipe['parent_checkpoint_sha256'] != SOURCE_SHA:
                raise ValueError('U must continue directly from S')
        else:
            widening = recipe['initial_widening']
            if (widening['source_checkpoint_sha256'] != SOURCE_SHA or widening['factor'] != factor
                    or widening['target_parameters'] != count or widening['source_parameters'] != ARMS['U'][0]):
                raise ValueError('Unexpected uniform-width initializer ancestry')
            initializer_sha = recipe['parent_checkpoint_sha256']
            if len(initializer_sha) != 64 or initializer_sha == SOURCE_SHA:
                raise ValueError('Widened checkpoint must descend from its initializer')
            code_sha = widening['source_code_sha256']
            if len(code_sha) != 64 or any(c not in '0123456789abcdef' for c in code_sha):
                raise ValueError('Missing widening implementation identity')
            widening_source = Path(__file__).with_name('widen_darian_decoder.py')
            if widening_source.exists() and sha(widening_source) != code_sha:
                raise ValueError('Widening implementation differs from initializer')
            checks = widening['checks']
            if len(checks) != 24 or {x['annotation_id'] for x in checks} != {x['id'] for x in rows}:
                raise ValueError('Initializer must check all 24 validation readings')
            for check in checks:
                for field in ('wave_max_abs_delta', 'wave_relative_L2_delta',
                              'magnitude_max_abs_delta', 'phase_max_abs_delta'):
                    if not math.isfinite(check[field]) or check[field] < 0:
                        raise ValueError('Invalid initializer preservation checks')
                if check['wave_relative_L2_delta'] > 1e-5:
                    raise ValueError('Initializer changed the source waveform')
        inventory = json.loads((path.parent/'feature-manifest.json').read_text())
        fingerprint = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
        if fingerprint != recipe['feature_inventory_sha256']:
            raise ValueError('Feature inventory differs from training recipe')
        inventories.append(inventory)
        models[key], states[key] = model, saved
        identities[key] = dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha(path),
                               weight_file_bytes=path.stat().st_size, parameters=actual,
                               updates=saved['step'], recipe=recipe)
    fields = ('train_annotation_sha256', 'validation_annotation_sha256', 'feature_inventory_sha256',
              'training_readings', 'validation_readings', 'seed', 'batch', 'crop_frames', 'learning_rate',
              'weight_decay', 'loss', 'device', 'cpu_threads', 'trainer_source_sha256',
              'model_source_sha256', 'tiny_voca_losses_sha256', 'tiny_voca_train_sha256',
              'parent_updates', 'parent_lineage_updates', 'input_units', 'sample_rate', 'hop')
    for field in fields:
        if len({json.dumps(saved['recipe'][field], sort_keys=True) for saved in states.values()}) != 1:
            raise ValueError('Matched recipe differs in ' + field)
    if len({saved['step'] for saved in states.values()}) != 1:
        raise ValueError('Compare equal additional update counts')
    updates = states['U']['step']
    if not 0 < updates <= 2000:
        raise ValueError('Expected positive additional updates within the experiment cap')
    fixed = dict(seed=73, batch=4, crop_frames=64, learning_rate=.0002,
                 cpu_threads=4, device='mps', validation_readings=24)
    if any(states['U']['recipe'][k] != v for k, v in fixed.items()):
        raise ValueError('Unexpected fixed training settings')
    if any(x != inventories[0] for x in inventories[1:]):
        raise ValueError('Matched feature inventories differ')
    for row in rows:
        if sha(corpus/'features'/row['path']) != inventories[0][row['path']]:
            raise ValueError('Validation feature contents changed')
    return models, identities


def host_info():
    result = dict(platform=platform.platform(), torch_version=str(torch.__version__), threads=2)
    for key in ('hw.model', 'machdep.cpu.brand_string', 'hw.memsize'):
        query = subprocess.run(['sysctl', '-n', key], capture_output=True, text=True, check=False)
        result[key] = query.stdout.strip() if query.returncode == 0 else None
    return result


def benchmark(models, samples):
    result = dict(host=host_info(), device='cpu', threads=2, warmups_per_clip=2,
                  timed_runs_per_clip=5, scope='decoder forward including Fourier synthesis only',
                  excluded=['feature loading', 'checkpoint loading', 'level matching', 'WAV encoding',
                            'text processing', 'text-to-feature model', 'playback'], models={})
    with torch.inference_mode():
        for key, model in models.items():
            readings = []
            for item, data in samples:
                for _ in range(2):
                    checked_wave(model, data)
                times = []
                for _ in range(5):
                    start = time.perf_counter()
                    wave = model(data['mel'][None])
                    elapsed = time.perf_counter() - start
                    if wave.shape != data['wave'][None].shape or not torch.isfinite(wave).all():
                        raise ValueError('Invalid timed decoder output')
                    times.append(elapsed)
                duration = data['wave'].numel()/24000
                median = statistics.median(times)
                readings.append(dict(annotation_id=item['annotation_id'], style=item['style'],
                                     audio_seconds=duration, raw_seconds=times,
                                     median_seconds=median, real_time_factor=median/duration))
            duration = sum(x['audio_seconds'] for x in readings)
            total = sum(x['median_seconds'] for x in readings)
            result['models'][key] = dict(clips=readings, total_audio_seconds=duration,
                sum_clip_median_seconds=total, duration_weighted_real_time_factor=total/duration)
    return result


def main(args):
    torch.set_num_threads(2)
    paths = dict(U=args.small, V=args.medium, W=args.large)
    original_hashes = {path: sha(path) for path in [args.references, *paths.values()]}
    reference = json.loads(args.references.read_text())
    rows = [json.loads(s) for s in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    if len(rows) != 24 or len({r['id'] for r in rows}) != 24:
        raise ValueError('Expected 24 unique validation readings')
    models, identities = load_models(paths, reference, args.corpus, rows)
    selected = {item['style'].lower(): item for item in reference['items']}
    if len(reference['items']) != 3 or set(selected) != {'curious', 'excited', 'sad'}:
        raise ValueError('Expected Curious, Excited and Sad reference readings')
    samples = []
    for style in ('curious', 'excited', 'sad'):
        item = selected[style]
        row = next(r for r in rows if r['id'] == item['annotation_id'])
        feature = args.corpus/'features'/row['path']
        if sha(feature) != item['feature_sha256']:
            raise ValueError('Selected reference features changed')
        data = torch.load(feature, map_location='cpu', weights_only=True)
        for key in ('S', 'I', 'B'):
            clip = item['clips'][key]
            source = args.references.parent/clip['file']
            if sha(source) != clip['sha256']:
                raise ValueError('Immutable reference audio changed')
            original_hashes[source] = clip['sha256']
            info = sf.info(source)
            if info.samplerate != 24000 or info.channels != 1 or info.frames != data['wave'].numel():
                raise ValueError('Reference audio length or sample format differs')
        samples.append((item, data))
    if args.out.exists():
        raise ValueError('Preserve existing listening output; choose a fresh directory')
    args.out.mkdir(parents=True)
    report = dict(kind='matched_decoder_capacity', quality='Awaiting human listening review',
                  labels=LABELS, models=identities, source_model=reference['models']['S'],
                  source_checkpoint_sha256=SOURCE_SHA, reference_manifest_sha256=sha(args.references),
                  renderer_source_sha256=sha(__file__),
                  decoder_source_sha256=sha(Path(__file__).with_name('darian_compact_decoder.py')),
                  sample_rate=24000, performer_involved=False, vocos_called_for_new_clips=False,
                  full_5m_pipeline=False, items=[], limitations=[
                      'Recorded features and timing are supplied. This is decoder reconstruction, not text generation.',
                      'Larger decoders expand the diagnostic budget; this does not preserve a full-system 5M budget.',
                      'Equal additional updates do not imply equal compute or identical optimization dynamics.',
                      'Validation readings are development data and numerical losses do not establish voice quality.',
                      'CPU timing is decoder-only, not complete TTS latency; fixed threads, three clips and short repeated runs.',
                      'Weight-file size is recorded; peak RAM is not measured.'])
    report['cpu_benchmark'] = benchmark(models, samples)
    with torch.inference_mode():
        for index, (item, data) in enumerate(samples, 1):
            current = {k: item[k] for k in ('style', 'text', 'annotation_id', 'feature_sha256')}
            current['clips'] = {}
            for key in ORDER:
                dest = args.out/f'{index:02d}-{item["style"].lower()}-{key}.wav'
                if key in models:
                    current['clips'][key] = write_wave(checked_wave(models[key], data), dest)
                else:
                    old = item['clips'][key]
                    shutil.copyfile(args.references.parent/old['file'], dest)
                    if sha(dest) != old['sha256']:
                        raise ValueError('Reference copy identity differs')
                    current['clips'][key] = dict(old, file=dest.name)
            report['items'].append(current)
    for path, expected in original_hashes.items():
        if sha(path) != expected:
            raise ValueError('Original checkpoint, manifest or reference changed during rendering')
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Larger decoder listening test</title><style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:930px;margin:auto;padding:30px 20px 80px}h1{font-size:32px;line-height:1.2}article{background:white;padding:18px;border:1px solid #d4ddd4;border-radius:10px;margin:14px 0}audio{width:100%;display:block;margin-top:12px}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#586260}details{border-top:1px solid #bdc9c0;margin-top:25px;padding-top:18px}summary{cursor:pointer;font-size:24px;font-weight:600}a{color:#265e48}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px;border-bottom:1px solid #d4ddd4}</style><main><p class="small">Darian · listening comparison</p><h1>Does a larger sound generator help?</h1><div class="note"><b>Start with Curious S → U → V → W.</b><p>S is the previous robotic version. U continues its training at the same size. V and W have more parameters. Compare them with I, the earlier near-acceptable hybrid, and B, the Vocos reference.</p></div><p>Listen for word clarity, buzz, breath and voice texture. All clips use recorded features and timing. This tests the sound generator.</p>''']
    for index, item in enumerate(report['items']):
        page.append(f'<details {"open" if index == 0 else ""}><summary>{html.escape(item["style"].title())}</summary><p>“{html.escape(item["text"])}”</p>')
        for key in ORDER:
            page.append(f'<article><b>{key}. {LABELS[key]}</b><audio controls preload="none" src="{item["clips"][key]["file"]}"></audio></article>')
        page.append('</details>')
    page.append('<details><summary>Speed and experiment details</summary><p>Local CPU sound generation only, with two threads. Each reading has two warmups and five timed runs. A real-time factor below 1 means the decoder produced audio faster than its playback duration.</p><table><tr><th>Version</th><th>Parameters</th><th>CPU real-time factor</th></tr>')
    for key, identity in identities.items():
        rtf = report['cpu_benchmark']['models'][key]['duration_weighted_real_time_factor']
        page.append(f'<tr><td>{key}</td><td>{identity["parameters"]:,}</td><td>{rtf:.3f}</td></tr>')
    page.append(f'</table><p>Each new version received {identities["U"]["updates"]:,} additional updates. V and W started from wider copies of S with verified near-equal initial audio.</p>')
    page.extend(f'<p class="small">{html.escape(note)}</p>' for note in report['limitations'])
    page.append('<p><a href="manifest.json">Audio hashes, training recipes and raw timings</a></p></details></main><script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>')
    (args.out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.out/'index.html').write_text('\n'.join(page))
    if sha(__file__) != report['renderer_source_sha256']:
        raise ValueError('Renderer source changed during rendering')
    print(json.dumps(dict(out=str(args.out), updates=identities['U']['updates'],
                          parameters={k:v['parameters'] for k,v in identities.items()})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('small', 'medium', 'large', 'references', 'corpus', 'out', 'lock'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)
