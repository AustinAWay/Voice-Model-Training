import unittest
import torch

from darian_cycle_critic import CycleCritic, generator_loss, voiced_cycles


class CriticTest(unittest.TestCase):
    def test_mask_and_updates(self):
        torch.manual_seed(9)
        rate, hop = 24000, 256
        lengths = torch.tensor([16, 8])
        frequency = torch.full((2, 16), 200.)
        voiced = torch.ones_like(frequency)
        voiced[0, 4:9] = 0
        fake = torch.randn(2, 16 * hop, requires_grad=True)
        real = torch.randn_like(fake)
        clipped = fake.detach().clone()
        clipped[1, 8*hop:] = 200
        original = voiced_cycles(fake, frequency, voiced, lengths, rate, hop)
        other = voiced_cycles(clipped, frequency, voiced, lengths, rate, hop)
        torch.testing.assert_close(original, other)
        critic = CycleCritic()
        optimizer = torch.optim.Adam(critic.parameters())
        before = critic.score.weight.detach().clone()
        loss = generator_loss(critic,optimizer,fake,real,frequency,voiced,lengths,rate,hop)
        loss.backward()
        self.assertTrue(torch.isfinite(fake.grad).all())
        self.assertGreater(fake.grad.abs().max().item(), 0)
        self.assertFalse(torch.equal(before, critic.score.weight))
        self.assertEqual(generator_loss(critic,optimizer,fake,real,frequency,voiced*0,lengths,rate,hop).item(), 0)
