"""Recording-oracle interventions on a frozen decoder, without model training.

Waveforms are [1,N], spectra [1,513,T+1]. Analyze both complete waveforms
on the same grid, then change exactly one named component per intervention.
The renderer owns provenance; the browser owns optional local ratings only.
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


LABELS = {
    '1': 'Recording through the same Fourier analysis and synthesis',
    '2': 'Our latest rejected Y decoder, unchanged',
    '3': 'Our frequency strengths with recording wave alignment',
    '4': 'Recording frequency strengths with our wave alignment',
    '5': 'Our output with the low frequencies replaced by the recording',
    '6': 'Our output with the high frequencies replaced by the recording',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze(wave):
    return torch.stft(wave, 1024, 256, window=torch.hann_window(1024),
                      center=True, return_complex=True)


def synthesize(spectrum, length):
    return torch.istft(spectrum, 1024, 256, window=torch.hann_window(1024),
                       center=True, length=length)


def interventions(recorded, generated):
    if recorded.shape != generated.shape or recorded.ndim != 2:
        raise ValueError('Expected matched [batch,samples] waveforms')
    real, own = analyze(recorded), analyze(generated)
    # Complementary smooth band masks avoid an abrupt frequency-bin seam.
    hz = torch.arange(513) * (24000 / 1024)
    position = ((hz - 1250) / 500).clamp(0, 1)
    low = (.5 + .5 * torch.cos(position * torch.pi))[None, :, None]
    spectra = {
        '1': real, '2': own,
        '3': torch.polar(own.abs(), real.angle()),
        '4': torch.polar(real.abs(), own.angle()),
        '5': low * real + (1-low) * own,
        '6': (1-low) * real + low * own,
    }
    waves = {key: synthesize(value, recorded.shape[-1]) for key, value in spectra.items()}
    torch.testing.assert_close(waves['1'], recorded, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(waves['2'], generated, atol=2e-6, rtol=2e-5)
    return waves, spectra


def page(items, labels=None, phase_bands=False):
    labels = LABELS if labels is None else labels
    out = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Find the robotic sound</title>
<style>body{font:18px/1.5 system-ui;background:#f5f4f0;color:#202526;margin:0}main{max-width:850px;margin:auto;padding:26px 20px 70px}h1{font-size:34px;line-height:1.2}article{background:white;padding:18px;border:1px solid #cbd5cc;border-radius:10px;margin:16px 0}audio{width:100%;display:block;margin:12px 0}select,textarea,button{font:inherit;padding:8px;max-width:100%}textarea{display:block;box-sizing:border-box;width:100%;margin-top:10px}summary{cursor:pointer;font-weight:650}details{margin:20px 0}.note{background:#e1ece4;padding:18px;border-radius:10px}.small{font-size:15px;color:#526054}button{cursor:pointer;margin:8px 8px 0 0}pre{white-space:pre-wrap}</style>
<main><p>Darian · diagnostic listening</p><h1>Find the robotic sound</h1><div class="note"><b>Start with Curious, clips 1 through 6.</b><p>Rate robotic sound from 0 = none to 4 = severe. Use ? if unsure. Note buzz, metallic sound, muffling, odd pitch, or broken joins separately if you can.</p><p>You can just reply in chat: <b>1: 0, 2: 4, 3: …</b></p></div><p>These clips hold the words, timing and model weights fixed. Clip 1 is the recording control; clip 2 is our latest rejected output. Clips 3–6 borrow specific parts of the recording. The recipe labels are folded below each clip so you can listen first.</p>''']
    for idx, item in enumerate(items):
        style = item['style']
        out.append(f'<details {"open" if idx == 0 else ""}><summary>{html.escape(style.title())}</summary><p>“{html.escape(item["text"])}”</p>')
        for key, clip in item['clips'].items():
            identifier = style+'-'+key
            options = '<option value="">Unrated</option>' + ''.join(f'<option value="{v}">{v}'+({'0': ' · none', '4': ' · severe', '?': ' · unsure'}.get(v, ''))+'</option>' for v in ('0','1','2','3','4','?'))
            out.append(f'<article><h2>Clip {key}</h2><audio controls preload="metadata" src="{clip["file"]}"></audio><label for="{identifier}">Robotic sound </label><select id="{identifier}" data-rating="{identifier}">{options}</select><textarea rows="2" data-note="{identifier}" aria-label="Notes for {style} clip {key}" placeholder="Optional: what sounds wrong?"></textarea><details><summary>What changed in clip {key}</summary><p>{html.escape(labels[key])}</p></details></article>')
        out.append('</details>')
    out.append(r'''<p class="small">Ratings stay in this browser. Nothing is submitted automatically. Copy the summary into chat or download it.</p><button id="copy">Copy ratings</button><button id="download">Download ratings</button><p id="status" role="status"></p><pre id="summary"></pre>
<details><summary>What this test can tell us</summary><p>If clip 3 improves clip 2, wave alignment becomes a stronger suspect. If clip 4 improves it, frequency strength becomes a stronger suspect. Clips 5 and 6 test whether replacing the lower or upper frequency region rescues the sound. The crossover fades between 1,250 and 1,750 Hz.</p><p>These mixtures can introduce their own artifacts because frequency strength and wave alignment depend on each other. A bad hybrid alone does not prove that either component is bad. If all mixtures fail, we have not isolated the cause. Clip 1 checks the common Fourier renderer.</p><p>This uses recorded spectral features and timing. It does not test our text performer, prove a training failure, or provide a deployable fix. No Vocos calls or new training are involved.</p><p><a href="manifest.json">Exact audio recipes, hashes and numerical checks</a></p></details></main>
<script>
const storageKey='darian-recording-oracle-v1';let saved={};try{saved=JSON.parse(localStorage.getItem(storageKey)||'{}')}catch(e){}
const fields=[...document.querySelectorAll('[data-rating],[data-note]')];
const collect=()=>Object.fromEntries(fields.map(e=>[(e.dataset.rating?'rating:':'note:')+(e.dataset.rating||e.dataset.note),e.value]));
const summary=()=>['curious','excited','sad'].map(s=>s+': '+fields.filter(e=>e.dataset.rating&&e.dataset.rating.startsWith(s+'-')).map(e=>{const id=e.dataset.rating;const r=e.value||'unrated';const n=document.querySelector('[data-note="'+id+'"]').value;return id.slice(s.length+1)+'='+r+(n?' ('+n+')':'')}).join(', ')).join('\n');
function refresh(){try{localStorage.setItem(storageKey,JSON.stringify(collect()))}catch(e){document.getElementById('status').textContent='Browser storage unavailable. Copy or download your ratings before leaving.'}document.getElementById('summary').textContent=summary()}
fields.forEach(e=>{e.value=saved[(e.dataset.rating?'rating:':'note:')+(e.dataset.rating||e.dataset.note)]||'';e.addEventListener('input',refresh)});refresh();
document.getElementById('copy').onclick=async()=>{try{await navigator.clipboard.writeText(summary());document.getElementById('status').textContent='Ratings copied. Paste them into chat.'}catch(e){document.getElementById('status').textContent='Copy unavailable. Select the summary below or download the ratings.'}};
document.getElementById('download').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify({test:'recording-oracle-v1',ratings:collect()},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='darian-diagnostic-ratings.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);
</script></html>''')
    rendered = '\n'.join(out)
    if phase_bands:
        rendered = rendered.replace('Find the robotic sound', 'Which wave alignment matters?')
        rendered = rendered.replace('Start with Curious, clips 1 through 6.', 'Compare Curious clips 2, 3, 7 and 8.')
        rendered = rendered.replace('1: 0, 2: 4, 3: …', '7 versus 8: better, worse, or tied?')
        rendered = rendered.replace('Clips 3–6 borrow specific parts of the recording.', 'Clip 3 replaces all wave alignment. Clip 7 replaces low-frequency wave alignment; clip 8 replaces high-frequency wave alignment. All three retain our frequency strengths before synthesis.')
        start = rendered.index('<details><summary>What this test can tell us</summary>')
        end = rendered.index('</details></main>', start)
        rendered = rendered[:start] + '''<details><summary>What this test can tell us</summary><p>Your earlier ranking was 1, then 3, then 5, then 4 tied with 6, then 2. That makes wave alignment the stronger lead, with frequency strengths also contributing.</p><p>Clips 1, 2 and 3 are exact copies of the earlier controls. Clips 7 and 8 replace only low- or high-frequency phase, with a smooth crossover from 1,250 to 1,750 Hz. We retain our frequency strengths before inverse Fourier synthesis. Synthesis can redistribute energy when mixed spectra are inconsistent.</p><p>A stronger rescue from 7 than 8 points toward low-frequency alignment; the reverse points toward high-frequency alignment. If only 3 improves, alignment across both regions or their interaction remains a suspect. These tests cannot yet establish why training learned the wrong behavior.</p><p>These are recording-assisted diagnostics, not deployable fixes. Recorded features and timing remain supplied. No training or Vocos calls.</p><p><a href="manifest.json">Recipes and provenance</a></p>''' + rendered[end:]
        rendered = rendered.replace('darian-recording-oracle-v1', 'darian-phase-bands-v1').replace('recording-oracle-v1', 'phase-bands-v1')
    return rendered


def main(args):
    torch.set_num_threads(2)
    reference = json.loads(args.references.read_text())
    identity = reference['models']['Y']
    tracked = {args.checkpoint: sha(args.checkpoint), args.references: sha(args.references), Path(__file__): sha(__file__)}
    if tracked[args.checkpoint] != identity['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the rejected Y listening test')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = CompactDecoder(**state['config']).eval().requires_grad_(False)
    model.load_state_dict(state['model'], strict=True)
    rows = [json.loads(line) for line in (args.corpus/'annotations/validation.jsonl').read_text().splitlines()]
    if args.out.exists():
        raise ValueError('Preserve previous output; choose a fresh directory')
    args.out.mkdir(parents=True)
    report = dict(kind='recording_oracle_component_interventions', status='awaiting_ratings',
                  training=False, vocos_called=False, performer_tested=False,
                  checkpoint_sha256=tracked[args.checkpoint], checkpoint=str(args.checkpoint),
                  decoder_parameters=sum(p.numel() for p in model.parameters()),
                  reference_manifest_sha256=tracked[args.references], labels=LABELS,
                  grid=dict(sample_rate=24000, n_fft=1024, hop=256, center=True, window='periodic Hann'),
                  spectra_source='STFT of actual rendered waveforms, not inconsistent raw model heads',
                  band_replacement='Complementary complex masks. Low=1 below1250Hz, raised-cosine fade to0 at1750Hz.',
                  selection='Same three development recordings; Y chosen before ratings, no quality selection',
                  limitations=['Not free-running TTS. Recorded conditioning and duration supplied.',
                    'Crossed spectra can be inconsistent; failed hybrids do not establish component fault.',
                    'This is a diagnostic intervention, not a model improvement or proof of training root cause.'], items=[])
    with torch.inference_mode():
        for idx, item in enumerate(reference['items'], 1):
            row = next(r for r in rows if r['id'] == item['annotation_id'])
            feature = args.corpus/'features'/row['path']
            tracked[feature] = sha(feature)
            if tracked[feature] != item['feature_sha256']:
                raise ValueError('Feature identity changed')
            data = torch.load(feature, map_location='cpu', weights_only=True)
            original, generated = data['wave'][None], model(data['mel'][None])
            waves, _ = interventions(original, generated)
            current = {key: item[key] for key in ('style', 'text', 'annotation_id', 'feature_sha256')}
            current['roundtrip_max_delta'] = dict(recording=float((waves['1']-original).abs().max()),
                                                  ours=float((waves['2']-generated).abs().max()))
            current['clips'] = {}
            old = args.references.parent/item['clips']['Y']['file']
            tracked[old] = sha(old)
            if tracked[old] != item['clips']['Y']['sha256']:
                raise ValueError('Prior Y audio changed')
            for key, wave in waves.items():
                dest = args.out/f'{idx:02d}-{item["style"]}-{key}.wav'
                # Keep clip2 byte-identical to the rejected Y, after proving the roundtrip.
                if key == '2':
                    check = args.out/f'.endpoint-{idx}.wav'
                    write_wave(generated, check)
                    if sha(check) != tracked[old]:
                        raise ValueError('Current Y does not reproduce prior Y exactly')
                    check.unlink()
                    shutil.copyfile(old, dest)
                    current['clips'][key] = dict(item['clips']['Y'], file=dest.name)
                else:
                    current['clips'][key] = write_wave(wave, dest)
                saved, sr = sf.read(dest)
                if sr != 24000 or saved.ndim != 1 or len(saved) != original.numel() or not torch.isfinite(torch.from_numpy(saved)).all():
                    raise ValueError('Invalid saved audio')
            report['items'].append(current)
    for path, expected in tracked.items():
        if sha(path) != expected:
            raise ValueError('Input changed while rendering: '+str(path))
    source = args.out/'sources'
    source.mkdir()
    for name in ('render_root_cause.py', 'darian_compact_decoder.py', 'render_compact_decoder.py'):
        shutil.copyfile(Path(__file__).with_name(name), source/name)
    report['sources'] = {p.name: sha(p) for p in source.iterdir()}
    (args.out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.out/'index.html').write_text(page(report['items']))
    print(json.dumps(dict(out=str(args.out), wavs=18, checkpoint_sha256=report['checkpoint_sha256'],
                          roundtrips=[x['roundtrip_max_delta'] for x in report['items']])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('checkpoint', 'corpus', 'references', 'out', 'lock'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    with args.lock.open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)
