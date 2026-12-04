import io
import json
import re
import threading
import unittest
import urllib.request
import wave
from unittest.mock import patch

import joblib
import playground
from source_filter import synthesize
from student import ROOT, render


class PlaygroundAudio(unittest.TestCase):
    @unittest.skipUnless((ROOT / "six-4m5-pooled" / "prosody.json").exists(), "local Darian checkpoint required")
    def test_default_playback_matches_the_evaluated_model_after_switching_versions(self):
        folder = ROOT / "six-4m5-pooled"
        model = joblib.load(folder / "acoustic.joblib")
        profiles = json.loads((folder / "prosody.json").read_text())["profiles"]
        text = "[worried] Wait, are you sure?"
        baseline = render(text, model).tobytes()
        adjusted = render(text, model, conditional_pitch=True, prosody=profiles).tobytes()
        project = render(text, model, conditional_pitch=True, prosody=profiles, synthesizer=synthesize).tobytes()
        self.assertNotEqual(baseline, adjusted)
        self.assertNotEqual(project, adjusted)
        with playground.ThreadingHTTPServer(("127.0.0.1", 0), playground.Playground) as server:
            origin = f"http://127.0.0.1:{server.server_port}"
            server.version = None
            server.inference_lock = threading.Lock()
            with patch.object(playground, "ORIGIN", origin):
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    with urllib.request.urlopen(origin) as response:
                        first_option = re.search(r'<option value="([^"]+)"', response.read().decode())
                        self.assertEqual(first_option.group(1), "six-4m5-prosody")
                    for selection, expected in (({}, adjusted), ({"version":"six-4m5-project"}, project),
                                                ({"version":"six-4m5-pooled"}, baseline), ({}, adjusted)):
                        req = urllib.request.Request(origin + "/generate", data=json.dumps(dict(text=text, **selection)).encode(),
                                                     headers={"Content-Type":"application/json", "Origin":origin})
                        with urllib.request.urlopen(req) as response, wave.open(io.BytesIO(response.read())) as wav:
                            self.assertEqual(wav.readframes(wav.getnframes()), expected)
                finally:
                    server.shutdown()
                    thread.join()
