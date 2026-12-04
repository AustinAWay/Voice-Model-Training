import unittest
import torch
from tiny_voca.config import Config
from darian_envelope import EnvelopeHead, ModulationHead


class EnvelopeTest(unittest.TestCase):
    def test_identity_and_padding(self):
        torch.manual_seed(41)
        c = Config()
        head = EnvelopeHead(c)
        hidden = torch.randn(2, 16, c.channels)
        lengths = torch.tensor([16, 7])
        wave = torch.randn(2, 16 * c.hop)
        wave[1, 7*c.hop:] = 0

        def render(h, w, n):
            spectrum, native = head.analyze(w)
            gain = head.gains(h, native[:, :h.shape[1]], n)
            return head.render(spectrum, gain, n)

        torch.testing.assert_close(render(hidden, wave, lengths),wave,atol=1e-6,rtol=1e-5)
        with torch.no_grad():
            head.output.weight.normal_(std=.1)
        changed = render(hidden, wave, lengths)
        self.assertGreater((wave-changed).abs().max().item(),.01)
        single = render(hidden[1:, :7], wave[1:, :7*c.hop], lengths[1:])
        torch.testing.assert_close(changed[1, :7*c.hop],single[0],atol=1e-6,rtol=1e-5)
        self.assertFalse(changed[1,7*c.hop:].any())

    def test_learned_modulation_preserves_lengths_and_ignores_padding(self):
        c = Config()
        head = ModulationHead(c)
        head.delta.copy_(torch.linspace(-.25,.5,head.delta.numel()).reshape_as(head.delta))
        wav = torch.randn(1,16*c.hop)
        h = torch.randn(1,16,c.channels)
        length = torch.tensor([7])
        wav[:,7*c.hop:] = 0
        def render(w, hidden):
            spectrum, native = head.analyze(w)
            gains = head.gains(hidden,native[:,:hidden.shape[1]],length)
            return head.render(spectrum,gains,length)
        grouped = render(wav,h)
        single = render(wav[:,:7*c.hop],h[:,:7])
        torch.testing.assert_close(grouped[:,:7*c.hop],single)
        self.assertFalse(grouped[:,7*c.hop:].any())
