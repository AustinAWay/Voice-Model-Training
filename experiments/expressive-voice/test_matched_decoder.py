import unittest
import torch
from matched_decoder import MatchedDecoder


class ExportTest(unittest.TestCase):
    def test_export_preserves_synthesis_on_short_and_variable_length_text_features(self):
        torch.manual_seed(812)
        original = MatchedDecoder(width=8).eval()
        original.inverse_bank.uniform_(0,.1)
        original.magnitude_bank.uniform_(0,.1)
        copy = MatchedDecoder(width=8).eval()
        copy.load_state_dict(original.state_dict())
        with torch.inference_mode():
            for frames in (1,7,80):
                mel = torch.randn(2,frames,80)
                wave = copy(mel)
                self.assertEqual(wave.shape,(2,frames*256))
                self.assertTrue(torch.isfinite(wave).all())
                torch.testing.assert_close(wave,original(mel),atol=0,rtol=0)
                self.assertGreater(float(wave.std()),0.)
