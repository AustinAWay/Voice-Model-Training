"""Listen to predicted native features with a fixed decoder, or the project decoder."""
import argparse
import html
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import shutil

import soundfile as sf
import torch
from torch import nn

from darian_sandbox import SandboxVoice, speak_text
from matched_decoder import MatchedDecoder
from native_acoustics import NativeHead, add_last_frame, add_pitch, predict_padded
from render_compact_decoder import write_wave, sha


def native_prediction(head, features):
    return predict_padded(head, add_last_frame(features))


class AudioPath(nn.Module):
    def __init__(self, head, old_head, compact, teacher):
        super().__init__()
        self.head, self.old, self.compact, self.teacher = head, old_head, compact, teacher
        self.mode = 'native'

    def forward(self, acoustic, f0, lengths, **unused):
        waves = []
        for i,n in enumerate(lengths.tolist()):
            h = acoustic[i:i+1,:n]
            if self.mode == 'old':
                mel = self.old.head(h) * self.old.scale + self.old.mean
                features = self.compact.convert(mel)
            else:
                features = native_prediction(self.head,add_pitch(h,f0[i:i+1,:n]))
            if self.mode == 'compact':
                mag,phase = self.compact.predict(features).transpose(1,2).chunk(2,1)
                wave = torch.istft(torch.polar(mag.clamp(-16,4.60517).exp(),phase),1024,256,
                                   window=torch.hann_window(1024),length=n*256)
            else:
                wave = self.teacher.decode(features.transpose(1,2))
            waves.append(wave[0])
        return nn.utils.rnn.pad_sequence(waves,batch_first=True)


class Listening:
    def __init__(self,base,assets,name):
        from vocos import Vocos
        torch.set_num_threads(2)
        self.base,self.name = base,name
        self.out = base/'student'/name
        self.report = json.loads((self.out/'result.json').read_text())
        self.voice = SandboxVoice(base.parent.parent)
        assert sha(self.voice.performer_path)==self.report['performer_sha256']
        def head(key):
            path = self.out/(key+'.pt')
            assert sha(path)==self.report['checkpoint_hashes'][key]
            saved = torch.load(path,weights_only=True)
            module = NativeHead(saved['inputs']).eval()
            module.load_state_dict(saved['model'])
            return module
        teacher = Vocos.from_hparams(assets/'config.yaml').eval()
        assert sha(assets/'pytorch_model.bin')==self.report['teacher_sha256']
        teacher.load_state_dict(torch.load(assets/'pytorch_model.bin',weights_only=True))
        compact = MatchedDecoder().eval()
        compact.load_state_dict(torch.load(base/'student/matched-voice-long-20261209/decoder.pt',weights_only=True)['model'])
        self.path = AudioPath(head('text'),self.voice.model.vocoder,compact,teacher).eval()
        self.voice.model.vocoder = self.path
        self.bridge = head('bridge')

    @torch.inference_mode()
    def say(self,text,style,mode):
        if mode not in ('native','old','compact') or style not in self.voice.setup['styles']:
            raise ValueError('Choose an available voice path and delivery.')
        if not isinstance(text,str) or not 1<=len(text.strip())<=500 or not any(c.isalpha() and c.isascii() for c in text):
            raise ValueError('Enter 1–500 characters of English text.')
        self.path.mode = mode
        wave,_ = speak_text(self.voice.model,text.strip(),style,seed=73,peak=None)
        if wave.numel()<1024 or not torch.isfinite(wave).all() or wave.abs().max()<1e-8:
            raise ValueError('The model could not render that text.')
        return wave

    @torch.inference_mode()
    def render(self):
        audition = self.base/'vocos-audition-20261207'
        page = audition/self.name
        page.mkdir()
        corpus = self.base/'student/darian-tiny-voca-wide'
        control = audition/'line1-input-control'
        ref = json.loads((control/'manifest.json').read_text())
        rows = [json.loads(s) for s in (corpus/'annotations/validation.jsonl').read_text().splitlines()]
        row = next(r for r in rows if r['id']==ref['recording_id'])
        stored = torch.load(corpus/'features'/row['path'],weights_only=True)
        fixed = self.path.teacher.decode(native_prediction(self.bridge,(stored['mel'][None]+5)/5).transpose(1,2))
        write_wave(fixed,page/'input-repaired.wav')
        for key in ('Native','T'):
            source = control/(key+'.wav')
            assert sha(source)==ref['clips'][key]['sha256']
            shutil.copyfile(source,page/source.name)
        def player(file,label):
            return f'<p>{html.escape(label)}<audio controls preload="metadata" src="{file}"></audio></p>'
        body = ['<h1>Native voice comparison</h1><p><a href="http://127.0.0.1:18791/">Try your own text</a></p>',
                '<h2>Same recording and Vocos decoder</h2>',html.escape(row['text']),
                player('Native.wav','Native · your good reference'),player('input-repaired.wav','Repaired · learned conversion from the same recorded 80 bands'),
                player('T.wav','1T · previous conversion')]
        test = json.loads((corpus/'annotations/test.jsonl').read_text().splitlines()[0])
        for i,(text,style) in enumerate([(row['text'],row['speaker']),(test['text'],test['speaker']),
                                        ("The last train leaves in ten minutes. Can we still make it?",'curious')],1):
            body.append(f'<h2>From text {i}</h2><p>{html.escape(text)}</p>')
            for mode,label in [('native','New · direct native features through Vocos'),('old','Old · converted predictions through Vocos'),('compact','New · direct native features through our compact decoder')]:
                path = page/f'text-{i}-{mode}.wav'
                write_wave(self.say(text,style,mode),path)
                body.append(player(path.name,label))
        (page/'index.html').write_text(document('Native voice comparison',''.join(body)))
        (page/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(page.glob('*.wav'))},indent=2)+'\n')


def document(title,body):
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>{title}</title><style>body{{max-width:43rem;margin:2rem auto;padding:0 1rem;font:18px/1.5 system-ui;color:#18251f;background:#f8f7f1}}'
            'audio,textarea{width:100%;display:block;margin:.4rem 0 1rem}select,button,textarea{font:inherit}button{margin:1rem 0}</style>'
            f'<main>{body}</main></html>')


def serve(listener,port):
    styles = ''.join(f'<option>{html.escape(s)}</option>' for s in listener.voice.setup['styles'])
    form = document('Test native acoustic features','<h1>Try your own text</h1><form><label>Text<textarea maxlength="500" required>'
        'The last train leaves in ten minutes. Can we still make it?</textarea></label><label>Delivery <select id="style">'+styles+
        '</select></label><p><label>Voice path <select id="mode"><option value="native">New · native features with Vocos</option>'
        '<option value="old">Old · converted features with Vocos</option><option value="compact">New · our compact decoder</option></select></label></p>'
        '<button>Generate speech</button></form><output></output><audio controls></audio><script>'
        'const q=s=>document.querySelector(s);let url;q("form").onsubmit=async e=>{e.preventDefault();q("button").disabled=true;'
        'q("output").textContent="Generating…";try{let r=await fetch("/audio",{method:"POST",headers:{"Content-Type":"application/json"},'
        'body:JSON.stringify({text:q("textarea").value,style:q("#style").value,mode:q("#mode").value})});if(!r.ok)throw Error(await r.text());'
        'if(url)URL.revokeObjectURL(url);url=URL.createObjectURL(await r.blob());q("audio").src=url;q("output").textContent="Ready";'
        '}catch(err){q("output").textContent=err.message}finally{q("button").disabled=false}}</script>')
    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,content,kind):
            self.send_response(code)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        def do_GET(self):
            if self.path!='/':
                return self.send_error(404)
            self.reply(200,form.encode(),'text/html; charset=utf-8')
        def do_POST(self):
            if self.path!='/audio' or self.headers.get_content_type()!='application/json':
                return self.send_error(400)
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096:
                    raise ValueError('Request is too large.')
                request = json.loads(self.rfile.read(size))
                wave = listener.say(request['text'],request['style'],request['mode'])
                buffer = io.BytesIO()
                energy = wave.unfold(0,480,240).square().mean(-1)
                active = energy[energy > 10**(-4.5)]
                rms = float((active.mean() if len(active) else wave.square().mean()).sqrt())
                gain = min(10**(-23/20)/max(rms,1e-8),.95/float(wave.abs().max()))
                sf.write(buffer,(wave*gain).numpy(),24000,format='WAV',subtype='PCM_16')
                self.reply(200,buffer.getvalue(),'audio/wav')
            except (KeyError,ValueError,TypeError) as exc:
                self.reply(400,str(exc).encode(),'text/plain')
    HTTPServer(('127.0.0.1',port),Handler).serve_forever()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('assets',type=Path)
    parser.add_argument('name')
    parser.add_argument('--serve',type=int)
    args=parser.parse_args()
    listener=Listening(args.base,args.assets,args.name)
    if args.serve:
        serve(listener,args.serve)
    else:
        listener.render()
