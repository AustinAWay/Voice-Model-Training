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
