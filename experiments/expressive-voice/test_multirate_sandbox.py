import io
import json
import unittest
import wave
from http.client import HTTPConnection
from threading import Thread

import torch

from darian_project import Comparison
from multirate_sandbox import Session, project_server


class SandboxTests(unittest.TestCase):
    def test_invalid_inputs_are_rejected_before_inference(self):
        listener = Comparison.__new__(Comparison)
        listener.styles = ("curious", "neutral")
        for text, style, mode in [
            ("   ", "curious", "compact"),
            ("!" * 4, "neutral", "original"),
            ("a" * 501, "neutral", "compact"),
            ("Hi", "unknown", "original"),
            ("Hi", "curious", "arbitrary"),
        ]:
            with self.subTest(style=style, mode=mode), self.assertRaises(ValueError):
                listener.say(text, style, mode)

    def test_page_and_wav_route(self):
        class Fixture:
            styles = ("neutral", "curious")
            counts = {"original": 4584851, "compact": 3737141}

            def say(self, text, style, mode):
                self.request = text, style, mode
                return torch.linspace(-0.2, 0.2, 2400)

        fixture = Fixture()
        with project_server(Session(fixture), "127.0.0.1", 0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                tab = HTTPConnection(*server.server_address, timeout=3)
                tab.request("GET", "/")
                html = tab.getresponse().read().decode()
                self.assertEqual(html.lower().count("<!doctype html>"), 1)
                self.assertIn('modes=["compact", "original"]', html)
                self.assertIn("['Compact','Original']", html)
                self.assertIn("3.74M values", html)
                self.assertIn('value="curious" selected', html)
                self.assertNotIn("M2 · Male", html)
                body = json.dumps({"text": "Hello", "style": "curious", "mode": "compact"})
                tab.request("POST", "/audio", body, {"Content-Type": "application/json"})
                response = tab.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                self.assertEqual(fixture.request, ("Hello", "curious", "compact"))
                with wave.open(io.BytesIO(response.read())) as audio:
                    self.assertEqual(audio.getparams()[:4], (1, 2, 24000, 2400))
                tab.close()
            finally:
                server.shutdown()
                thread.join()
