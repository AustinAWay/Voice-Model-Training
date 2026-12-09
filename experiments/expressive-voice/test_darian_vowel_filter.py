import unittest

import torch
from tiny_voca.data import VOWEL_IDS
from darian_vowel_filter import VowelFilter


class VowelBoundaryTest(unittest.TestCase):
    def test_same_duration_and_exact_consonants_with_zero_length_phones(self):
        net = VowelFilter(76, 6)
        vowel = min(VOWEL_IDS)
        tokens = torch.tensor([1, vowel, 1, vowel, 1])
        durations = torch.tensor([3, 5, 0, 4, 6])
        wave = torch.randn(int(durations.sum())*256)
        changed = net.render(wave, tokens, durations, torch.tensor(0))
        mask = net.vowels[tokens].repeat_interleave(durations*256)
        self.assertEqual(changed.shape, wave.shape)
        self.assertTrue(torch.equal(wave[~mask], changed[~mask]))
        self.assertFalse(torch.equal(wave[mask], changed[mask]))
        self.assertTrue(torch.isfinite(changed).all())
        self.assertTrue(torch.equal(changed, net.render(wave, tokens, durations, torch.tensor(0))))

    def test_all_consonants_bypass_filter(self):
        net = VowelFilter(76, 6)
        wave = torch.randn(256)
        self.assertTrue(torch.equal(wave, net.render(wave, torch.tensor([1]), torch.tensor([1]), torch.tensor(0))))


class VowelInputTest(unittest.TestCase):
    def test_zero_initialized_input_correction_preserves_existing_audio(self):
        from types import SimpleNamespace
        from darian_excitation import ExcitationDecoder
        from darian_vowel_input import InputCorrection
        torch.manual_seed(120)
        decoder = ExcitationDecoder(gate_pulses=True).eval()
        net = InputCorrection(76,6).eval()
        post = VowelFilter(76,6).eval()
        performer = SimpleNamespace(vocoder=SimpleNamespace(decoder=decoder),vowel_filter=post)
        features = torch.randn(1,15,100)-4
        tokens = torch.tensor([1,min(VOWEL_IDS),1,1])
        durations = torch.tensor([3,7,0,4])
        speaker = torch.tensor(0)
        with torch.inference_mode():
            wave,pitch,_ = decoder(features)
            original = post.render(wave[0],tokens,durations,speaker)
            changed = net.render(performer,original,features,pitch,tokens,durations,speaker)
            self.assertTrue(torch.equal(original,changed))
            net.regression[-1].bias.fill_(.5)
            changed = net.render(performer,original,features,pitch,tokens,durations,speaker)
            mask = post.vowels[tokens].repeat_interleave(durations*256)
            self.assertTrue(torch.equal(original[~mask],changed[~mask]))
            self.assertFalse(torch.equal(original[mask],changed[mask]))
