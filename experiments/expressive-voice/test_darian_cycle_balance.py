import unittest
import torch
from tiny_voca.data import VOWEL_IDS
from darian_cycle_balance import CycleBalance


class CycleBalanceTest(unittest.TestCase):
    def test_matches_duration_and_only_processes_vowel_samples(self):
        phone=min(VOWEL_IDS)
        renderer=CycleBalance(76,6)
        tokens=torch.tensor([1,phone,1,1])
        durations=torch.tensor([2,9,0,2])
        hz=torch.linspace(135.,170.,13)
        wave=torch.randn(13*256,generator=torch.Generator().manual_seed(146))*.05
        original=renderer.render(wave,tokens,durations,0,hz)
        torch.testing.assert_close(wave,original,rtol=1e-5,atol=1e-6)
        renderer.gain[phone,0]=.6
        changed=renderer.render(wave,tokens,durations,0,hz)
        self.assertEqual(wave.shape,changed.shape)
        outside=(tokens!=phone).repeat_interleave(durations*256)
        self.assertTrue(torch.equal(wave[outside],changed[outside]))
        self.assertFalse(torch.equal(wave[~outside],changed[~outside]))
        self.assertTrue(torch.isfinite(changed).all())

    def test_silent_short_vowel_stays_silent(self):
        renderer=CycleBalance(76,6)
        renderer.gain.fill_(.8)
        wave=torch.zeros(256)
        result=renderer.render(wave,torch.tensor([min(VOWEL_IDS)]),torch.tensor([1]),0,torch.tensor([200.]))
        self.assertTrue(torch.equal(result,wave))
