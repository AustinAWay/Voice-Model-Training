import unittest

import torch
from tiny_voca.config import Config

from darian_envelope import SpeakerColorHead


class SpeakerColorTest(unittest.TestCase):
    def test_resonance_shift_learns_without_changing_frame_count(self):
        torch.manual_seed(20)
        c = Config()
        head = SpeakerColorHead(c)
        h = torch.randn(1, 16, c.channels)
        lengths = torch.tensor([11])
        signal = torch.randn(1, 16 * c.hop)
        signal[:, 11*c.hop:] = 0

        def render(x, hidden):
            spectrum, color = head.analyze(x)
            gains = head.gains(hidden, color[:, :hidden.shape[1]], lengths)
            return head.render(spectrum, gains, lengths)

        estimate = render(signal, h)
        torch.testing.assert_close(estimate, signal, atol=1e-6, rtol=1e-5)
        (estimate[:, 1:] - estimate[:, :-1]).abs().mean().backward()
        self.assertGreater(head.control[-1].weight.grad.norm().item(), 0)
        with torch.no_grad():
            head.control[-1].weight.normal_(std=.2)
        changed = render(signal, h)
        self.assertGreater((changed-signal).abs().max().item(), 0.01)
        torch.testing.assert_close(changed[:, :11*c.hop], render(signal[:, :11*c.hop], h[:, :11]))
        self.assertFalse(changed[:, 11*c.hop:].any())

    def test_phone_tone_masks_padded_samples_and_preserves_identity_at_start(self):
        from darian_envelope import PhoneToneHead
        torch.manual_seed(19)
        c = Config()
        head = PhoneToneHead(c)
        h = torch.randn(2,8,c.channels)
        n = torch.tensor([8,3])
        x = torch.randn(2,8*c.hop)
        x[1,3*c.hop:] = 0
        s,color = head.analyze(x)
        value = head.gains(h,color[:,:8],n)
        torch.testing.assert_close(x,head.render(s,value,n),atol=1e-6,rtol=1e-5)
        with torch.no_grad():
            head.profile.normal_(std=.6)
        out = head.render(s,head.gains(h,color[:,:8],n),n)
        self.assertFalse(out[1,3*c.hop:].any())
        self.assertGreater((x-out).abs().max().item(),.01)
