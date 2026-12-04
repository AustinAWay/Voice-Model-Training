import os
import unittest
from unittest.mock import patch

import torch
from tiny_voca.config import Config
from tiny_voca.model import TinyVoca
from tiny_voca.text import frontend, set_frontend

from darian_voca import ASSETS
from speak_darian import speak_text


@unittest.skipUnless(
    (ASSETS / "phonemizer/lexicon.tsv").exists(), "requires local pronunciation data"
)
class WholeScriptTests(unittest.TestCase):
    def test_opt_in_and_both_length_fallbacks(self):
        self.addCleanup(set_frontend, frontend())
        set_frontend("own")
        with patch.dict(os.environ, DIZIONE_DATA=str(ASSETS / "phonemizer")):
            torch.manual_seed(3)
            m = TinyVoca(
                Config(
                    channels=32,
                    heads=2,
                    encoder_layers=1,
                    prosody_layers=1,
                    acoustic_layers=1,
                    feedforward=32,
                    predictor_channels=16,
                )
            ).eval()
            text = "Come back to the station before the train arrives. Walk home with me before the rain starts."
            # Fixed durations make the frame-limit case independent of random weights.
            with torch.no_grad():
                m.duration.out.weight.zero_()
                m.duration.out.bias.fill_(1.7)
            base, _ = speak_text(m, text, "M2")
            joined, parts = speak_text(m, text, "M2", whole_script=True)
            self.assertEqual(len(parts), 1)
            self.assertFalse(torch.equal(base, joined))
            # Bounded context keeps nearby sentences together and covers long passages in order.
            m.context_tokens = len(parts[0])
            grouped, groups = speak_text(m, " ".join([text] * 3), "M2")
            self.assertEqual(len(groups), 3)
            self.assertTrue(all(group.ids == parts[0].ids for group in groups))
            self.assertGreater(torch.nn.functional.cosine_similarity(grouped[:len(joined)], joined, dim=0).item(), 0.99999)
            del m.context_tokens
            for attribute, limit in [
                ("max_frames", len(joined) // m.config.hop - 1),
                ("max_tokens", len(parts[0]) - 1),
            ]:
                from dataclasses import replace

                config = replace(m.config, **{attribute: limit})
                with patch.object(m, "config", config):
                    expected, parts = speak_text(m, text, "M2")
                    actual, split = speak_text(m, text, "M2", whole_script=True)
                    self.assertGreater(len(parts), 1)
                    self.assertEqual(len(parts), len(split))
                    self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main()
