import unittest
import torch
from probe_mel_shape_head import LinearStats, normalized_shape, replace_shape


class MelShapeProbeTest(unittest.TestCase):
    def test_linear_probe_recovers_known_unseen_mapping(self):
        torch.manual_seed(12)
        x = torch.randn(250, 8)
        weight, bias = torch.randn(8, 5), torch.randn(5)
        stats = LinearStats(8, 5)
        stats.add(x, x@weight+bias)
        state = stats.solve(1e-10)
        unseen = torch.randn(25, 8)
        actual = torch.nn.functional.linear(unseen, state['weight'], state['bias'])
        torch.testing.assert_close(actual, unseen@weight+bias)

    def test_replacement_retains_original_power_and_new_frequency_distribution(self):
        torch.manual_seed(15)
        original, shape = torch.randn(2, 31, 80), torch.randn(2, 31, 80)-5
        actual = replace_shape(original, shape)
        torch.testing.assert_close(torch.logsumexp(actual,-1), torch.logsumexp(original,-1))
        torch.testing.assert_close(actual.softmax(-1), shape.softmax(-1))
        torch.testing.assert_close(normalized_shape(actual), normalized_shape(shape))


if __name__ == '__main__':
    unittest.main()
