"""Loopback text-to-speech sandbox. No training, Vocos generator or recorded inputs.

Text -> Dizione phones -> TinyVoca timing/prosody/acoustics [1,T,192]
-> saved mel head [1,T,80] log power -> selected CompactDecoder ->24kHz mono.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import uuid

import numpy as np
import torch
from torch import nn
from tiny_voca.config import Config
from tiny_voca.infer import speak_text
from tiny_voca.model import TinyVoca
from tiny_voca.text import frontend_fingerprint, set_frontend
from darian_compact_decoder import CompactDecoder
from render_compact_decoder import write_wave


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table_values(value):
    if isinstance(value, dict):
        return sum(table_values(v) for v in value.values())
    if isinstance(value, list):
        return sum(table_values(v) for v in value)
    return int(type(value) in (float, int))


class MelDecoder(nn.Module):
    def __init__(self, config, weight, bias, decoder):
        super().__init__()
        self.head = nn.Linear(config.channels, config.n_mels)
        self.head.load_state_dict(dict(weight=weight, bias=bias))
        self.decoder = decoder
        self.shape_head = None
        self.scale, self.mean = config.mel_scale, config.mel_mean

    def forward(self, acoustic, f0, lengths, **unused):
        log_power = self.head(acoustic) * self.scale + self.mean
        if self.shape_head is not None:
            shape = self.shape_head(acoustic)
            log_power = shape - torch.logsumexp(shape, -1, keepdim=True) + torch.logsumexp(log_power, -1, keepdim=True)
        if not torch.isfinite(log_power).all():
            raise ValueError('The text model produced invalid sound features.')
        waves = [self.decoder(row[None, :int(n)])[0] for row, n in zip(log_power, lengths)]
        return nn.utils.rnn.pad_sequence(waves, batch_first=True)


class SandboxVoice:
    def __init__(self, root):
        self.root = Path(root)
        student = self.root/'outputs/expressive-voice/student'
        self.frontend = student/'tiny-voca-assets/phonemizer'
        os.environ['DIZIONE_DATA'] = str(self.frontend)
        set_frontend('own')
        self.performer_path = student/'darian-tiny-voca-wide/full-context/last.pt'
        saved = torch.load(self.performer_path, map_location='cpu', mmap=True, weights_only=True)
        if frontend_fingerprint() != saved['recipe']['frontend']:
            raise ValueError('Pronunciation inventory differs from the trained performer.')
        config = Config.from_dict(saved['recipe']['config'])
        self.model = TinyVoca(config).eval().requires_grad_(False)
        self.model.load_state_dict({k.removeprefix('model.'): v for k, v in saved['system'].items()
                                   if k.startswith('model.')}, strict=True)
        old_total = sum(p.numel() for p in self.model.parameters())
        old_renderer = sum(p.numel() for p in self.model.vocoder.parameters())
        probe = self.root/'outputs/expressive-voice/vocos-audition-20261207/causal-investigation/matched-overfit'
        self.paths = {'10': probe/'G-diagnostic-only.pt', '9': probe/'M-diagnostic-only.pt',
                      '11': probe/'W-diagnostic-only.pt',
                      'Y': student/'native-vocos-adversarial-20261207/decoder.pt'}
        self.labels = {'10': '10 · accepted sentence fit · mel + critics',
                       '9': '9 · accepted sentence fit · mel',
                       '11': '11 · accepted sentence fit · waveform',
                       'Y': 'Y · broader training baseline'}
        self.decoder_hashes = {key: sha(path) for key, path in self.paths.items()}
        first = torch.load(self.paths['10'], map_location='cpu', weights_only=True)
        decoder = CompactDecoder(**first['config']).eval().requires_grad_(False)
        decoder.load_state_dict(first['model'], strict=True)
        replacement = MelDecoder(config, saved['system']['mel_head.weight'],
                                 saved['system']['mel_head.bias'], decoder).eval().requires_grad_(False)
        self.model.vocoder = replacement
        self.selected = '10'
        heads = self.root/'outputs/expressive-voice/vocos-audition-20261207/mel-head-probe'
        self.shape_paths = {'corpus': heads/'corpus-shape-head.pt',
                            'sentence': heads/'sentence-only-shape-head.pt'}
        self.shape_hashes = {k: sha(p) for k,p in self.shape_paths.items()}
        self.acoustic = 'original'
        with np.load(self.frontend/'g2p.npz') as arrays:
            g2p = sum(a.size for a in arrays.values())
        tables = sum(table_values(json.loads((self.frontend/name).read_text()))
                     for name in ('align.json', 'homographs.json'))
        performer = old_total - old_renderer
        head = sum(p.numel() for p in replacement.head.parameters())
        generator = sum(p.numel() for p in decoder.parameters())
        neural = sum(p.numel() for p in self.model.parameters()) + g2p
        assert neural == performer + head + generator + g2p
        import dizione
        self.setup = dict(sample_rate=24000, audio='mono PCM16 WAV', device='Mac CPU · 2 threads',
                          parts=[dict(name='Pronunciation neural model', parameters=g2p),
                                 dict(name='Text, timing, prosody and acoustics', parameters=performer),
                                 dict(name='Acoustic-to-mel prediction head', parameters=head),
                                 dict(name='Selected sound decoder', parameters=generator)],
                          neural_parameters=neural, learned_table_values=tables,
                          total_learned_values=neural+tables, old_renderer_parameters_replaced=old_renderer,
                          old_complete_learned_values=old_total+g2p+tables,
                          float32_neural_weight_MB=neural*4/1e6,
                          pipeline=['English text', 'Dizione pronunciation', 'Predicted timing and prosody',
                                    'Predicted80-bin mel power', 'Our sound decoder', '24kHz audio'],
                          styles=list(config.speakers), decoders=self.labels,
                          text_limit=1000, default_decoder='10', default_style='curious',
                          recorded_features_used=False, vocos_generator_used=False,
                          performer_checkpoint_sha256=sha(self.performer_path),
                          decoder_checkpoint_sha256=self.decoder_hashes,
                          pronunciation_build=dizione.identity()['fingerprint'],
                          acoustic_paths={'original': 'Original text features · earlier sandbox',
                                          'corpus': 'Corpus shape head · clip 21 text path',
                                          'sentence': 'Sentence-fit shape head · diagnostic overfit'},
                          acoustic_notes={'original': 'Earlier sandbox path; clip 17 on the reference sentence.',
                                          'corpus': 'Matches clip 21 with its reference text, Curious delivery and decoder 10. Its validation feature accuracy did not improve.',
                                          'sentence': 'Uses the head fitted to the clip 19 sentence. Clip 19 also had recorded timing/prosody; free text here predicts both. Unseen-text quality is unproven.'},
                          default_acoustic='original', feature_head_parameters=head,
                          shape_checkpoint_sha256=self.shape_hashes,
                          caveat='Clips 19 and 20 use recorded timing/prosody. This sandbox predicts them from text. Decoder 10 was fitted to one sentence; these are diagnostic models, and free-text quality is still poor.')

    def generate(self, text, style, decoder, acoustic='original'):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
            raise ValueError('Enter between 1 and 1,000 characters of English text.')
        text = text.strip()
        if not re.search('[A-Za-z0-9]', text):
            raise ValueError('Enter English words or numbers to read aloud.')
        if any(len(word) > 80 for word in re.findall('[A-Za-z]+', text)):
            raise ValueError('A word is too long. Please shorten it.')
        if not isinstance(style, str) or style not in self.setup['styles']:
            raise ValueError('Choose one of the available delivery styles.')
        if not isinstance(decoder, str) or decoder not in self.paths:
            raise ValueError('Choose one of the available decoders.')
        if not isinstance(acoustic, str) or acoustic not in self.setup['acoustic_paths']:
            raise ValueError('Choose one of the available feature prediction paths.')
        if acoustic != self.acoustic:
            if acoustic == 'original':
                self.model.vocoder.shape_head = None
            else:
                path = self.shape_paths[acoustic]
                if sha(path) != self.shape_hashes[acoustic]:
                    raise RuntimeError('A feature head checkpoint changed. Restart the sandbox.')
                state = torch.load(path, map_location='cpu', weights_only=True)['head']
                head = nn.Linear(self.model.config.channels, self.model.config.n_mels).eval().requires_grad_(False)
                head.load_state_dict(state, strict=True)
                self.model.vocoder.shape_head = head
            self.acoustic = acoustic
        if self.selected != decoder:
            path = self.paths[decoder]
            if sha(path) != self.decoder_hashes[decoder]:
                raise RuntimeError('A decoder checkpoint changed. Restart the sandbox to use it.')
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['config'] != self.model.vocoder.decoder.config:
                raise ValueError('The selected decoder has a different architecture.')
            self.model.vocoder.decoder.load_state_dict(saved['model'], strict=True)
            self.selected = decoder
        with torch.inference_mode():
            wave, phones = speak_text(self.model, text, style, seed=73, peak=None)
        if wave.numel() < 1024 or not torch.isfinite(wave).all() or float(wave.abs().max()) < 1e-8:
            raise ValueError('This combination produced no usable audio. Try another decoder or style.')
        return wave, len(phones)


class SandboxHandler(BaseHTTPRequestHandler):
    timeout = 20

    def reply(self, status, body, mime):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; media-src 'self' blob:; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def json(self, status, value):
        self.reply(status, json.dumps(value).encode(), 'application/json')

    def valid_host(self):
        return self.headers.get('Host') == self.server.origin.removeprefix('http://')

    def do_GET(self):
        if not self.valid_host():
            return self.json(403, dict(error='Use the local sandbox address.'))
        path = urlsplit(self.path).path
        if path == '/':
            return self.reply(200, self.server.page, 'text/html; charset=utf-8')
        if path == '/setup':
            return self.json(200, self.server.voice.setup)
        if re.fullmatch('/audio/[a-f0-9]{32}\\.wav', path):
            file = self.server.out/path.rsplit('/', 1)[1]
            if file.is_file():
                return self.reply(200, file.read_bytes(), 'audio/wav')
        return self.json(404, dict(error='Not found.'))

    def do_POST(self):
        if (not self.valid_host() or self.path != '/generate' or self.headers.get('Origin') != self.server.origin
                or self.headers.get_content_type() != 'application/json'):
            return self.json(403, dict(error='Generate speech from the local sandbox page.'))
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 16384:
                raise ValueError('The request is too large or empty.')
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError('Send an object containing text, style and decoder.')
        except (ValueError, json.JSONDecodeError):
            return self.json(400, dict(error='Invalid speech request. Enter up to 1,000 characters.'))
        if not self.server.inference_lock.acquire(blocking=False):
            return self.json(409, dict(error='Another reading is being generated. Try again shortly.'))
        try:
            with self.server.compute_lock.open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return self.json(409, dict(error='A training job is using the shared compute. Try after it finishes.'))
                if sum(p.stat().st_size for p in self.server.out.iterdir() if p.is_file()) > 256*1024**2:
                    return self.json(507, dict(error='The sandbox output folder reached 256 MiB. Archive generated files before making more.'))
                import shutil
                if shutil.disk_usage(self.server.out).free < 5*1024**3:
                    return self.json(507, dict(error='Less than 5 GiB of disk space is free. Free space before generating more.'))
                started = time.monotonic()
                acoustic = payload.get('acoustic', 'original')
                wave, utterances = self.server.voice.generate(payload.get('text'), payload.get('style'), payload.get('decoder'), acoustic)
                name = uuid.uuid4().hex
                clip = write_wave(wave, self.server.out/(name+'.wav'))
                seconds = time.monotonic() - started
                info = dict(id=name, audio='/audio/'+name+'.wav', seconds=clip['seconds'],
                            generation_seconds=seconds, real_time_factor=seconds/clip['seconds'], utterances=utterances,
                            decoder=payload['decoder'], style=payload['style'], acoustic=acoustic,
                            total_learned_values=self.server.voice.setup['total_learned_values'] + (15440 if acoustic != 'original' else 0),
                            neural_parameters=self.server.voice.setup['neural_parameters'] + (15440 if acoustic != 'original' else 0),
                            recorded_features_used=False, vocos_generator_used=False)
                record = dict(info, text=payload['text'], clip=clip,
                              performer_sha256=self.server.voice.setup['performer_checkpoint_sha256'],
                              decoder_sha256=self.server.voice.decoder_hashes[payload['decoder']],
                              shape_head_sha256=self.server.voice.shape_hashes.get(acoustic))
                (self.server.out/(name+'.json')).write_text(json.dumps(record, indent=2)+'\n')
                return self.json(200, info)
        except ValueError as exc:
            return self.json(400, dict(error=str(exc)))
        except Exception:
            traceback.print_exc()
            return self.json(500, dict(error='Speech generation failed. The local server log has details.'))
        finally:
            self.server.inference_lock.release()


def make_server(root, out, port=18790):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(('127.0.0.1', port), SandboxHandler)
    server.daemon_threads = True
    server.origin = f'http://127.0.0.1:{server.server_port}'
    server.voice = SandboxVoice(root)
    server.page = Path(__file__).with_suffix('.html').read_bytes()
    server.out = out
    server.compute_lock = Path(root)/'outputs/expressive-voice/student/compute.lock'
    server.inference_lock = threading.Lock()
    (out/'setup.json').write_text(json.dumps(server.voice.setup, indent=2)+'\n')
    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18790)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with make_server(args.root, args.out, args.port) as server:
        print(json.dumps(dict(url=server.origin, **server.voice.setup)), flush=True)
        server.serve_forever()
