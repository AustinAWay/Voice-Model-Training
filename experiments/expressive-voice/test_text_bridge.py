import unittest
import torch
from diagnose_text_bridge import level_shape_controls


class LevelShapeTest(unittest.TestCase):
    def test_each_intervention_changes_only_its_named_feature_component(self):
        torch.manual_seed(4)
        recorded, predicted = torch.randn(1,20,80), torch.randn(1,20,80)-3
        level, shape = level_shape_controls(recorded, predicted)
        torch.testing.assert_close(torch.logsumexp(level,-1), torch.logsumexp(recorded,-1))
        torch.testing.assert_close(torch.logsumexp(shape,-1), torch.logsumexp(predicted,-1))
        torch.testing.assert_close(level.softmax(-1), predicted.softmax(-1))
        torch.testing.assert_close(shape.softmax(-1), recorded.softmax(-1))


if __name__ == '__main__':
    unittest.main()
