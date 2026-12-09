"""Check the exported decoder on periodicity and render a text-only listening pair."""
import hashlib
import html
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import torch
from darian_sandbox import SandboxVoice, speak_text
from matched_decoder import MatchedDecoder
from fit_aligned_phase import PulsePhase, context, join_frames, spectral_error
from darian_phase_clock import FrozenMagnitude
from render_compact_decoder import sha, write_wave


def periodicity(wave):
    """Peak normalized autocorrelation over 60–500 Hz in 40 ms frames."""
    frames = wave.flatten().unfold(0,960,256)
    frames = frames - frames.mean(-1,keepdim=True)
    corr = torch.fft.irfft(torch.fft.rfft(frames,n=2048).abs().square())
    energy = torch.nn.functional.pad(frames.square().cumsum(-1),(1,0))
    lag = torch.arange(48,401)
    denom = (energy[:,960-lag]*(energy[:,-1:]-energy[:,lag])).clamp_min(1e-10).sqrt()
    return (corr[:,lag]/denom).amax(-1), frames.square().mean(-1)


@torch.inference_mode()
def main(base, name, assets):
    torch.set_num_threads(2)
    student = base/'student'
    store = student/name
    page = base/'vocos-audition-20261207'/name
    report = json.loads((store/'result.json').read_text())
    net = MatchedDecoder().eval()
    net.load_state_dict(torch.load(store/'decoder.pt',weights_only=True)['model'])
    old = torch.load(student/'phase-pulse-aligned-20261209/decoder.pt',weights_only=True)
    gmag = FrozenMagnitude(old['magnitude_config'])
    gmag.load_state_dict(old['magnitude'])
    gphase = PulsePhase().eval()
    gphase.load_state_dict(old['phase'])
    corpus = student/'darian-tiny-voca-wide'
    class MagnitudeSwap(torch.nn.Module):
        def forward(self, mel):
            learned_wave = net(mel)
            window = torch.hann_window(1024)
            spectrum = torch.stft(learned_wave,1024,256,window=window,pad_mode='constant',return_complex=True)
            return torch.istft(torch.polar(gmag(mel).exp(),spectrum.angle()),1024,256,window=window,
                               length=learned_wave.shape[-1])
    swap = MagnitudeSwap()
    errors = {'H':[], 'G':[], 'K':[]}
    matched_errors = {k:[] for k in errors}
    for line in (corpus/'annotations/test.jsonl').read_text().splitlines():
        row = json.loads(line)
        features = torch.load(corpus/'features'/row['path'],weights_only=True)
        mel = features['mel'][None]
        ref, power = periodicity(features['wave'])
        active = power > 10**(-4.5)
        for label, wave in [('H',net(mel)), ('K',swap(mel)), ('G',join_frames(gmag(mel)[0].T.exp(),gphase(context(mel[0]))))]:
            assert wave.numel()==features['wave'].numel()
            original = features['wave'].flatten()
            balanced = wave * (original.norm()/wave.norm().clamp_min(1e-8))
            matched_errors[label].append(spectral_error(balanced,original))
            profile,_ = periodicity(wave)
            errors[label].append(float((profile[active]-ref[active]).abs().mean()))
    lookup = {r['id']:int(i) for i,r in report['clips'].items()}
    for split in ('test','validation'):
        for line in (corpus/'annotations'/(split+'.jsonl')).read_text().splitlines():
            row = json.loads(line)
            if row['id'] in lookup:
                mel = torch.load(corpus/'features'/row['path'],weights_only=True)['mel'][None]
                i = lookup[row['id']]
                path = page/f'{i}-K.wav'
                write_wave(swap(mel),path)
                report['clips'][str(i)]['hashes']['K'] = sha(path)
    report['test_energy_matched_spectral_error_vs_recording'] = {k:sum(v)/len(v) for k,v in matched_errors.items()}
    report['test_periodicity_MAE_vs_recording'] = {k:sum(v)/len(v) for k,v in errors.items()}
    # Use the same predicted acoustics for both text-only decoders.
    voice = SandboxVoice(base.parent.parent)
    sentence = "There's a blue envelope under the coffee cup. Did you leave it there?"
    style = 'curious'
    assert style in voice.setup['styles']
    mel_inputs = []
    def remember(_module,args):
        mel_inputs.append(args[0].detach().clone())
    hook = net.register_forward_pre_hook(remember)
    voice.model.vocoder.decoder = net
    wave,_ = speak_text(voice.model,sentence,style,seed=73,peak=None)
    hook.remove()
    h = write_wave(wave,page/'text-H.wav')
    class Previous(torch.nn.Module):
        def forward(self, mel):
            expected = mel_inputs.pop(0)
            torch.testing.assert_close(mel,expected,atol=0,rtol=0)
            return join_frames(gmag(mel)[0].T.exp(),gphase(context(mel[0])))[None]
    voice.model.vocoder.decoder = Previous()
    wave,_ = speak_text(voice.model,sentence,style,seed=73,peak=None)
    assert not mel_inputs
    g = write_wave(wave,page/'text-G.wav')
    voice.model.vocoder.decoder = swap
    wave,_ = speak_text(voice.model,sentence,style,seed=73,peak=None)
    k = write_wave(wave,page/'text-K.wav')
    from vocos import Vocos
    teacher = Vocos.from_hparams(assets/'config.yaml').eval()
    assert sha(assets/'pytorch_model.bin') == report['teacher_sha256']
    teacher.load_state_dict(torch.load(assets/'pytorch_model.bin',weights_only=True))
    class TeacherReference(torch.nn.Module):
        def forward(self, mel):
            return teacher.decode(net.convert(mel).transpose(1,2))
    voice.model.vocoder.decoder = TeacherReference()
    wave,_ = speak_text(voice.model,sentence,style,seed=73,peak=None)
    t = write_wave(wave,page/'text-T.wav')
    report['K'] = dict(parameters=report['parameters']+sum(p.numel() for p in gmag.parameters()),
                       method='Phase measured on H output with the earlier frozen magnitude predictor')
    report['text_only'] = dict(text=sentence,style=style,seed=73,H=h,G=g,K=k,T=t,
                               performer_sha256=sha(voice.performer_path))
    index = page/'index.html'
    section = (f'<section id="free-text"><h2>From text alone</h2><p>{html.escape(sentence)}</p>'
               '<p>H · New decoder<br><audio controls src="text-H.wav"></audio></p>'
               '<p>G · Previous decoder<br><audio controls src="text-G.wav"></audio></p></section>')
    markup = index.read_text()
    if '1-K.wav' not in markup:
        for i in range(1,5):
            tag = f'<p>{i}T ·'
            markup = markup.replace(tag,f'<p>{i}K · H phase with the earlier magnitude predictor<br><audio controls src="{i}-K.wav"></audio></p>'+tag)
    section = section.replace('</section>','<p>K · H phase with the earlier magnitude predictor<br><audio controls src="text-K.wav"></audio></p></section>')
    section = section.replace('</section>','<p>T · Vocos on predicted features<br><audio controls src="text-T.wav"></audio></p></section>')
    if 'id="free-text"' in markup:
        markup = markup[:markup.index('<section id="free-text">')] + '</main>'
    index.write_text(markup.replace('</main>',section+'</main>'))
    for path in (index,*sorted(page.glob('*.wav'))):
        with urlopen('http://127.0.0.1:18789/'+name+'/'+path.name,timeout=4) as response:
            assert hashlib.sha256(response.read()).hexdigest()==sha(path)
    print(report['test_periodicity_MAE_vs_recording'],flush=True)
    (store/'checked-result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
