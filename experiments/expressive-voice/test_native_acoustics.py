import unittest
import torch
from native_acoustics import NativeHead, add_last_frame, add_pitch, predict_padded


class NativeFeatureContract(unittest.TestCase):
    def test_full_render_matches_training_crops_and_has_final_stft_frame(self):
        torch.manual_seed(692)
        h = torch.randn(1,41,192)
        features = add_last_frame(add_pitch(h,torch.full((1,41),180.)))
        model = NativeHead(features.shape[-1],width=8).eval()
        entire = predict_padded(model,features)
        self.assertEqual(entire.shape,(1,42,100))
        patch = model(features[:,1:38])
        torch.testing.assert_close(patch[:,14:-14],entire[:,15:24])
        short = predict_padded(model,add_last_frame(features[:,:1]))
        self.assertEqual(short.shape,(1,2,100))
