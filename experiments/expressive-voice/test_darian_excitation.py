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

    def test_pulse_suppression_uses_voicing_without_changing_confident_voiced_frames(self):
        model=ExcitationDecoder()
        features=torch.zeros(1,8,100)
        silent_noise=torch.zeros(1,7*256)
        with torch.no_grad():
            model.controls.bias[1]=-4
            model.controls.bias[102:]=10
            baseline=model(features,silent_noise)[0]
            self.assertGreater(float(baseline.abs().max()),0)
            model.gate_pulses=True
            gated=model(features,silent_noise)[0]
            self.assertEqual(float(gated.abs().max()),0)
            model.controls.bias[1]=4
            voiced=model(features,silent_noise)[0]
            model.gate_pulses=False
            torch.testing.assert_close(voiced,model(features,silent_noise)[0],atol=0,rtol=0)

    def test_unknown_word_prediction_returns_only_learned_phone_inventory(self):
        net=LetterPhones(['a','t'])
        self.assertTrue(set(net.pronounce('zorbled')).issubset(net.phones))
