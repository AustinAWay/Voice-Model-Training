import builtins
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
import wave

import torch
from darian_sandbox import make_server


ROOT = Path(os.environ.get('VOICE_MODEL_ROOT', '/Users/austinway/Documents/Codex/2026-12-03/new-chat-3/voice-interpreter'))
AVAILABLE = (ROOT/'outputs/expressive-voice/student/darian-tiny-voca-wide/full-context/last.pt').is_file()


@unittest.skipUnless(AVAILABLE, 'Requires the local speech and decoder checkpoints')
class SandboxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        original = builtins.__import__
        def guard(name, *args, **kwargs):
            if name == 'vocos' or name.startswith('vocos.'):
                raise AssertionError('Vocos generator import during sandbox inference')
            return original(name, *args, **kwargs)
        cls.block = mock.patch('builtins.__import__', side_effect=guard)
        cls.block.start()
        cls.server = make_server(ROOT, Path(cls.temp.name), 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.block.stop()
        cls.temp.cleanup()

    def post(self, data, origin=None):
        req = urllib.request.Request(self.server.origin+'/generate', data=json.dumps(data).encode(),
                                     headers={'Content-Type': 'application/json', 'Origin': origin or self.server.origin})
        return urllib.request.urlopen(req, timeout=30)

    def test_real_text_to_audio_and_changing_text_changes_audio(self):
        hashes = []
        for text in ('The silver bicycle waited beside the gate.', 'Please bring seven oranges tomorrow morning.'):
            with self.post(dict(text=text, style='curious', decoder='10')) as response:
                data = json.load(response)
            self.assertFalse(data['recorded_features_used'])
            self.assertFalse(data['vocos_generator_used'])
            with urllib.request.urlopen(self.server.origin+data['audio']) as response:
                raw = response.read()
            with wave.open(io.BytesIO(raw)) as audio:
                self.assertEqual((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), (1,2,24000))
                self.assertGreater(audio.getnframes(), 1024)
            hashes.append(raw)
        self.assertNotEqual(*hashes)

    def test_all_decoders_run_and_switching_back_is_deterministic(self):
        voice = self.server.voice
        text = 'Austin can test this voice with a new sentence.'
        first, _ = voice.generate(text, 'curious', '10')
        for key in ('9', '11', 'Y'):
            audio, _ = voice.generate(text, 'excited', key)
            self.assertTrue(torch.isfinite(audio).all())
            self.assertGreater(audio.numel(), 1024)
        again, _ = voice.generate(text, 'curious', '10')
        torch.testing.assert_close(first, again, atol=0, rtol=0)

    def test_parameter_count_covers_actual_active_modules(self):
        voice = self.server.voice
        active = sum(p.numel() for p in voice.model.parameters())
        self.assertEqual(active, 5239743)
        self.assertEqual(active+458682, voice.setup['neural_parameters'])
        self.assertEqual(voice.setup['total_learned_values'], 5701469)
        self.assertEqual(sum(p.numel() for p in voice.model.vocoder.decoder.parameters()), 743298)

    def test_invalid_inputs_and_cross_origin_do_not_generate(self):
        for data in (dict(text='',style='curious',decoder='10'),
                     dict(text='x'*1001,style='curious',decoder='10'),
                     dict(text='Hello.',style='invalid',decoder='10'),
                     dict(text='Hello.',style='curious',decoder='invalid')):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.post(data)
            self.assertEqual(error.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post(dict(text='Hello.',style='curious',decoder='10'), origin='https://example.com')
        self.assertEqual(error.exception.code, 403)
        with self.server.inference_lock:
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.post(dict(text='Hello.',style='curious',decoder='10'))
            self.assertEqual(error.exception.code, 409)


if __name__ == '__main__':
    unittest.main()
