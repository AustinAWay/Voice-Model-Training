import tempfile
from pathlib import Path
import unittest

import torch
from darian_direct import extract


class DirectBundleTest(unittest.TestCase):
    def test_replaces_only_wavemaking_weights_and_rejects_mismatched_performer(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'dictionary').mkdir()
            trunk=torch.tensor([1.0])
            source={'speech':{'encoder':trunk,'vocoder.decoder':torch.tensor([2.0])},'head_inputs':201,
                    'pronunciation':{'p':torch.tensor([3.0])}}
            parent={'model.encoder':trunk,'model.vocoder.harmonic.weight':torch.tensor([4.0])}
            torch.save(source,root/'voice.pt')
            torch.save({'system':parent},root/'parent.pt')
            extract(root/'parent.pt',root,root/'direct')
            result=torch.load(root/'direct/voice.pt',weights_only=True)
            self.assertEqual(set(result['speech']),{'encoder','vocoder.harmonic.weight'})
            self.assertTrue(torch.equal(result['speech']['encoder'],trunk))
            self.assertTrue(torch.equal(result['pronunciation']['p'],source['pronunciation']['p']))
            parent['model.encoder']=torch.tensor([9.0])
            torch.save({'system':parent},root/'parent.pt')
            with self.assertRaisesRegex(ValueError,'encoder'):
                extract(root/'parent.pt',root,root/'other')
            self.assertFalse((root/'other').exists())
