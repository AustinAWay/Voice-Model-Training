import html
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import soundfile as sf


def document(title,body):
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>{title}</title><style>body{{max-width:43rem;margin:2rem auto;padding:0 1rem;font:18px/1.5 system-ui;color:#18251f;background:#f8f7f1}}'
            'audio,textarea{width:100%;display:block;margin:.4rem 0 1rem}select,button,textarea{font:inherit}button{margin:1rem 0}</style>'
            f'<main>{body}</main></html>')


def create_server(listener,port,*,styles_list,choices,title,comparison_template=None,comparison_paths=None,
                  host='127.0.0.1',setup=None):
    synthesis_lock = Lock()
    styles = ''.join(f'<option>{html.escape(s)}</option>' for s in styles_list)
    modes = ''.join(f'<option value="{html.escape(key)}">{html.escape(label)}</option>' for key,label in choices)
    selector = (f'<p><label>Voice path <select id="mode">{modes}</select></label></p>' if len(choices)>1
                else f'<input type="hidden" id="mode" value="{html.escape(choices[0][0])}">')
    form = document(title,f'<h1>{html.escape(title)}</h1><form><label>Text<textarea maxlength="500" required>'
        'The last train leaves in ten minutes. Can we still make it?</textarea></label><label>Delivery <select id="style">'+styles+
        '</select></label>'+selector+
        '<button>Generate speech</button></form><output></output><audio controls></audio><script>'
        'const q=s=>document.querySelector(s);let url;q("form").onsubmit=async e=>{e.preventDefault();q("button").disabled=true;'
        'q("output").textContent="Generating…";try{let r=await fetch("/audio",{method:"POST",headers:{"Content-Type":"application/json"},'
        'body:JSON.stringify({text:q("textarea").value,style:q("#style").value,mode:q("#mode").value})});if(!r.ok)throw Error(await r.text());'
        'if(url)URL.revokeObjectURL(url);url=URL.createObjectURL(await r.blob());q("audio").src=url;q("output").textContent="Ready";'
        '}catch(err){q("output").textContent=err.message}finally{q("button").disabled=false}}</script>')
    if comparison_template is not None:
        first, second = comparison_paths or [('gated','Pulse suppression'),('vowels','Trained vowels')]
        body = comparison_template.read_text().replace('STYLE_OPTIONS', styles)
        body = body.replace('FIRST_LABEL', html.escape(first[1])).replace('SECOND_LABEL', html.escape(second[1]))
        body = body.replace('COMPARISON_MODES', json.dumps([first[0],second[0]]))
        form = body if body.lower().startswith('<!doctype html>') else document(title, body)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,content,kind):
            self.send_response(code)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(content)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(content)
        def do_GET(self):
            if self.path.partition('?')[0]!='/':
                return self.send_error(404)
            if setup is not None:
                with synthesis_lock:
                    page = setup.page(form)
            else:
                page = form
            self.reply(200,page.encode(),'text/html; charset=utf-8')
        def do_POST(self):
            if setup is not None and self.path == '/load':
                try:
                    if self.headers.get_content_type() != 'application/octet-stream':
                        raise ValueError('Select the direct voice.pt file.')
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 24 * 1024**2:
                        raise ValueError('Expected the standalone Darian voice under 24 MiB.')
                    payload = self.rfile.read(size)
                    with synthesis_lock:
                        setup.load(payload)
                    return self.reply(200, b'Ready', 'text/plain')
                except ValueError as exc:
                    return self.reply(400, str(exc).encode(), 'text/plain')
            if self.path!='/audio' or self.headers.get_content_type()!='application/json':
                return self.send_error(400)
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096:
                    raise ValueError('Request is too large.')
                request = json.loads(self.rfile.read(size))
                # Voice modes share one mutable model.
                with synthesis_lock:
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
    return ThreadingHTTPServer((host,port),Handler)


def serve(listener,port,**options):
    with create_server(listener,port,**options) as server:
        server.serve_forever()
