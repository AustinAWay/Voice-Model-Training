"""Pack and run Darian speech without a teacher or an external neural checkpoint."""
import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from torch import nn
import dizione
from dizione.convert import from_text
from dizione.engine import Phonemizer
from dizione.symbols import VOWEL_SET
from tiny_voca.config import Config
from tiny_voca.infer import speak_text
from tiny_voca.model import TinyVoca
from tiny_voca.text import set_frontend

from darian_excitation import ExcitationDecoder
from darian_pronunciation import LetterPhones
from native_acoustics import NativeHead, add_last_frame, add_pitch, predict_padded
from voice_tester import document, serve

STYLES = ('neutral','curious','excited','sad','angry','amused')


VOICE_PATHS = [('gated','Darian · pulse suppression trial'),('darian','Darian · original')]


class SpeechOutput(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.head = NativeHead(inputs)
        self.decoder = ExcitationDecoder()

    def forward(self, acoustic, f0, lengths, **unused):
        waves=[]
        for i,n in enumerate(lengths.tolist()):
            frames=add_last_frame(add_pitch(acoustic[i:i+1,:n],f0[i:i+1,:n]))
            wave,_,_=self.decoder(predict_padded(self.head,frames))
            waves.append(wave[0])
        return nn.utils.rnn.pad_sequence(waves,batch_first=True)


class Dictionary(Phonemizer):
    def __init__(self,path,phone_model):
        if (path/'g2p.npz').exists():
            raise ValueError('Unexpected neural asset in pronunciation dictionary')
        super().__init__(path)
        self.local_model=phone_model

    def guess(self,word):
        phones=from_text(' '.join(self.local_model.pronounce(word)))
        return phones if any(p in VOWEL_SET for p,_ in phones) else self.spell(word)


class Voice:
    def __init__(self,bundle, vowel_weights=None, cycle_balance=None, renderer_weights=None):
        torch.set_num_threads(2)
        saved=torch.load(bundle/'voice.pt',weights_only=True,map_location='cpu')
        config = Config.from_dict(saved['config'])
        if cycle_balance is None and (bundle/'balance.pt').is_file():
            cycle_balance = bundle/'balance.pt'
        if renderer_weights is None and (bundle/'renderer.pt').is_file():
            renderer_weights = bundle/'renderer.pt'
        if renderer_weights is not None:
            if saved.get('renderer') != 'direct' or vowel_weights is not None or cycle_balance is not None:
                raise ValueError('Vowel resynthesis requires the direct voice.')
            from darian_vowel_resynthesis import ResynthesisPerformer, VowelRenderer
            self.model = ResynthesisPerformer(config)
        elif cycle_balance is not None:
            if saved.get('renderer') != 'direct' or vowel_weights is not None:
                raise ValueError('Cycle balance requires the direct voice.')
            from darian_cycle_balance import CycleBalance, CycleBalancePerformer
            self.model = CycleBalancePerformer(config)
        elif vowel_weights is None:
            self.model = TinyVoca(config)
        else:
            from darian_vowel_filter import VowelFilter, VowelPerformer
            self.model = VowelPerformer(config)
        self.direct = saved.get('renderer') == 'direct'
        if not self.direct:
            self.model.vocoder=SpeechOutput(saved['head_inputs'])
        self.model.load_state_dict(saved['speech'],strict=True)
        if cycle_balance is not None:
            self.model.balance = CycleBalance(config.vocab_size,len(config.speakers))
            self.model.balance.load_state_dict(torch.load(cycle_balance,weights_only=True,map_location='cpu'))
        if renderer_weights is not None:
            checkpoint = torch.load(renderer_weights, weights_only=True, map_location='cpu')
            self.model.renderer = VowelRenderer(config.channels)
            self.model.renderer.head.load_state_dict(checkpoint['head'])
            if 'context' in checkpoint:
                from darian_vowel_context import VowelContext
                self.model.renderer.context = VowelContext(config.channels,config.vocab_size)
                self.model.renderer.context.load_state_dict(checkpoint['context'])
            if 'pulse' in checkpoint:
                from darian_vowel_pulse_shape import VowelPulseShape
                self.model.renderer.pulse = VowelPulseShape(config.channels)
                self.model.renderer.pulse.load_state_dict(checkpoint['pulse'])
        self.has_vowel_filter = vowel_weights is not None
        if self.has_vowel_filter:
            self.model.vowel_filter = VowelFilter(config.vocab_size, len(config.speakers))
            self.model.vowel_filter.load_state_dict(torch.load(vowel_weights, weights_only=True)['model'])
        self.model.eval()
        self.pronunciation=LetterPhones(saved['phones']).eval()
        self.pronunciation.load_state_dict(saved['pronunciation'])
        # Dizione's text normalization and lexicon remain shared; all new-word
        # neural predictions in this process use our dictionary-trained model.
        dizione._default=Dictionary(bundle/'dictionary',self.pronunciation)
        set_frontend('own')
        self.parameters=sum(p.numel() for m in (self.model,self.pronunciation) for p in m.parameters())

    @torch.inference_mode()
    def say(self,text,style,mode='darian'):
        if self.direct and mode not in ('direct','darian'):
            raise ValueError('Choose the direct renderer.')
        if not self.direct and mode not in ('darian','gated') and not (mode == 'vowels' and self.has_vowel_filter):
            raise ValueError('Reload the page to use the Darian voice.')
        if style not in self.model.config.speakers or not isinstance(text,str) or not 1<=len(text.strip())<=500:
            raise ValueError('Choose a listed delivery and enter 1–500 characters of English text.')
        if not any(c.isalpha() and c.isascii() for c in text):
            raise ValueError('Enter English words.')
        if self.has_vowel_filter:
            self.model.use_vowel_filter = mode == 'vowels'
        if not self.direct:
            self.model.vocoder.decoder.gate_pulses = mode in ('gated','vowels')
        wave,_=speak_text(self.model,text.strip(),style,seed=73,peak=None)
        if wave.numel()<1024 or not torch.isfinite(wave).all() or wave.abs().max()<1e-8:
            raise ValueError('Unable to synthesize this text')
        return wave


def pack(base,name):
    from render_compact_decoder import sha
    student=base/'student'
    work=student/name
    bundle=work/'bundle'
    bundle.mkdir()
    acoustic=student/'native-acoustics-20261209'
    parent=student/'darian-tiny-voca-wide/full-context/last.pt'
    meta=json.loads((acoustic/'result.json').read_text())
    assert sha(parent)==meta['performer_sha256']
    performer=torch.load(parent,map_location='cpu',weights_only=True,mmap=True)
    assert sha(acoustic/'text.pt')==meta['checkpoint_hashes']['text']
    head=torch.load(acoustic/'text.pt',weights_only=True)
    decoder=torch.load(work/'decoder.pt',weights_only=True)
    pron=torch.load(work/'pronunciation.pt',weights_only=True)
    state={k.removeprefix('model.'):v for k,v in performer['system'].items()
           if k.startswith('model.') and not k.startswith('model.vocoder.')}
    state.update({'vocoder.head.'+k:v for k,v in head['model'].items()})
    state.update({'vocoder.decoder.'+k:v for k,v in decoder['model'].items()})
    torch.save(dict(config=performer['recipe']['config'],speech=state,head_inputs=head['inputs'],
                    phones=pron['phones'],pronunciation=pron['model']),bundle/'voice.pt')
    dictionary=bundle/'dictionary'
    dictionary.mkdir()
    for file in ('lexicon.tsv','align.json','homographs.json','sources.json','LICENSE.cmudict','LICENSE.homograph-data'):
        shutil.copyfile(student/'tiny-voca-assets/phonemizer'/file,dictionary/file)
    return bundle


@torch.inference_mode()
def compare(base,name):
    from render_compact_decoder import sha, write_wave
    work=base/'student'/name
    voice=Voice(work/'bundle')
    corpus=base/'student/darian-tiny-voca-wide'
    audition=base/'vocos-audition-20261207'
    control=audition/'line1-input-control'
    row_id=json.loads((control/'manifest.json').read_text())['recording_id']
    row=next(r for s in (corpus/'annotations/validation.jsonl').read_text().splitlines()
             if (r:=json.loads(s))['id']==row_id)
    data=torch.load(corpus/'features'/row['path'],weights_only=True)
    acoustic=base/'student/native-acoustics-20261209'
    weights=torch.load(acoustic/'bridge.pt',weights_only=True)
    bridge=NativeHead(weights['inputs']).eval()
    bridge.load_state_dict(weights['model'])
    features=predict_padded(bridge,add_last_frame((data['mel'][None]+5)/5))
    wave,_,_=voice.model.vocoder.decoder(features)
    page=audition/name
    page.mkdir()
    clips={'darian':write_wave(wave,page/'darian.wav')}
    src=audition/'native-acoustics-20261209/input-repaired.wav'
    assert sha(src)==json.loads((src.parent/'manifest.json').read_text())[src.name]
    shutil.copyfile(src,page/'repaired-reference.wav')
    text='The last train leaves in ten minutes. Can we still make it?'
    start=time.perf_counter()
    free=voice.say(text,'curious')
    elapsed=time.perf_counter()-start
    clips['free']=write_wave(free,page/'text.wav')
    (page/'index.html').write_text(document('Darian listening test',
        '<h1>Darian listening test</h1><p><a href="http://127.0.0.1:18791/">Try your own text</a></p>'
        '<h2>Same repaired features</h2><p>Darian decoder<audio controls src="darian.wav"></audio></p>'
        '<p>Your earlier Repaired reference · Vocos decoder<audio controls src="repaired-reference.wav"></audio></p>'
        '<h2>From text alone</h2><p>'+text+'</p><audio controls src="text.wav"></audio>'))
    report=json.loads((work/'result.json').read_text())
    report.update(frontend='Dizione rules, CMUdict-derived lexicon and project-trained new-word predictor',
                  pronunciation=json.loads((work/'pronunciation.json').read_text()),
                  acoustic_head='Locally learned on log mel magnitude measurements of corpus waveforms',
                  data='Existing project speech corpus includes synthetic readings.',
                  end_to_end_parameters=voice.parameters,text_example_seconds=free.numel()/24000,
                  mac_cpu_generation_seconds=elapsed,clips=clips,comparison_reference_sha256=sha(src),
                  bundle_sha256=sha(work/'bundle/voice.pt'))
    (work/'checked.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','serve'))
    p.add_argument('base',type=Path)
    p.add_argument('name')
    p.add_argument('--port',type=int,default=18791)
    p.add_argument('--vowel-weights', type=Path)
    args=p.parse_args()
    if args.action=='prepare':
        pack(args.base,args.name)
        compare(args.base,args.name)
    else:
        voice=Voice(args.base/'student'/args.name/'bundle', args.vowel_weights)
        serve(voice,args.port,styles_list=STYLES,choices=[('direct','Direct waveform')] if voice.direct else VOICE_PATHS,title='Darian voice',
              comparison_template=Path(__file__).with_name('darian_vowel_sandbox.html') if args.vowel_weights else None)
