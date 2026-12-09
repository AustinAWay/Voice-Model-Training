import unittest

import torch
from tiny_voca.data import VOWEL_IDS

from darian_vowel_resynthesis import VowelRenderer
from darian_vowel_context import VowelContext


class VowelRendererTest(unittest.TestCase):
    def test_renderer_only_replaces_vowel_interiors(self):
        renderer = VowelRenderer(12)
        vowel = next(iter(VOWEL_IDS))
        consonant = next(i for i in range(32) if i not in VOWEL_IDS)
        tokens = torch.tensor([consonant,vowel,consonant])
        durations = torch.tensor([4,9,5])
        frames = int(durations.sum())
        hz = torch.linspace(135,190,frames)
        hidden = torch.zeros(frames,12)
        wave = torch.randn(frames*256)*.1
        with torch.no_grad():
            renderer.head[-1].bias[:40].fill_(.8)
            first = renderer.render(wave, hidden, hz, tokens, durations)
            second = renderer.render(wave, hidden, hz, tokens, durations)
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(torch.equal(first,second))
        self.assertTrue(torch.equal(wave[:1024],first[:1024]))
        self.assertTrue(torch.equal(wave[13*256:],first[13*256:]))
        self.assertGreater((wave-first).abs().max().item(), .001)

    def test_context_skips_zero_duration_phones_and_clamps_edges(self):
        hidden = torch.arange(7.)[:,None]
        tokens = torch.tensor([8,2,9,4])
        spans = torch.tensor([0,3,0,4])
        ctx, phones, time = VowelContext.gather_frames(hidden,tokens,spans)
        self.assertEqual(phones[0].tolist(),[2,2,4])
        self.assertEqual(phones[-1].tolist(),[2,4,4])
        self.assertEqual(ctx[0,0].item(),0)
        self.assertEqual(ctx[-1,-1].item(),6)
        self.assertTrue((time[:,0]>0).all() and (time[:,0]<1).all())
