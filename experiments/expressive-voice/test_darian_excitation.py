import unittest
import torch
from darian_excitation import ExcitationDecoder,analyze
from darian_pronunciation import LetterPhones


class DecoderContract(unittest.TestCase):
    def test_full_wave_frame_grid_and_finite_silence(self):
        net=ExcitationDecoder()
        with torch.no_grad():
            for length in (256,768,4096):
                # Native features include a final frame on the recording boundary.
                feat=torch.full((1,length//256+1,100),-11.5)
                wave,_,_=net(feat)
                self.assertEqual(wave.shape,(1,length))
                self.assertTrue(torch.isfinite(wave).all())
                torch.testing.assert_close(wave,net(feat)[0])
            x=torch.sin(torch.arange(4096)*.041)[None]
            self.assertEqual(net(analyze(x))[0].shape,x.shape)

    def test_unknown_word_prediction_returns_only_learned_phone_inventory(self):
        net=LetterPhones(['a','t'])
        self.assertTrue(set(net.pronounce('zorbled')).issubset(net.phones))
