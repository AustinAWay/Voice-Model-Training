"""Exercise the local-only pipeline with random fixtures and no saved speech models."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dizione
import torch
from tiny_voca.config import Config
from tiny_voca.model import TinyVoca
from tiny_voca.text import frontend, frontend_fingerprint, set_frontend

from darian_cycle_loss import cycle_loss
from darian_project import Comparison, project_models
from darian_pronunciation import LetterPhones
from pilot import fingerprint
from multirate_sandbox import Session
from train_project import run


class ProjectTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)
        self.addCleanup(set_frontend, frontend())
        self.addCleanup(setattr, dizione, "_default", dizione._default)
        set_frontend("own")
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.student = Path(self.folder.name)
        bundle = self.student / "darian-pulse-repair/bundle"
        (bundle / "dictionary").mkdir(parents=True)
        self.lexicon = bundle / "dictionary/lexicon.tsv"
        self.lexicon.write_text("hello\th ə l ˈoʊ\n")
        self.c = Config(
            speakers=("neutral", "curious"),
            channels=96,
            feedforward=128,
            predictor_channels=32,
            encoder_layers=1,
            prosody_layers=1,
            acoustic_layers=1,
        )
        model = TinyVoca(self.c)
        with torch.no_grad():
            model.duration.out.weight.zero_()
            model.duration.out.bias.fill_(1.8)
        phones = LetterPhones(["ˈoʊ"])
        buf = io.BytesIO()
        torch.save(
            {
                "config": self.c.to_dict(),
                "speech": model.state_dict(),
                "renderer": "direct",
                "pronunciation": phones.state_dict(),
                "phones": phones.phones,
            },
            buf,
        )
        self.data = buf.getvalue()
        (bundle / "voice.pt").write_bytes(self.data)

    def trust_fixture(self):
        for target, value in [
            ("DIRECT", hashlib.sha256(self.data).hexdigest()),
            ("LEXICON", fingerprint(self.lexicon)),
        ]:
            self.enterContext(patch("darian_project." + target, value))

    def test_fail_closed_before_deserializing(self):
        with patch("torch.load") as load, self.assertRaises(ValueError):
            project_models(self.data, self.lexicon)
        load.assert_not_called()
        with self.assertRaises(ValueError):
            Session().say("Hello", "M2", "original")

    def test_no_pretrained_frontend_or_public_voice(self):
        self.trust_fixture()
        with (
            patch("dizione.engine.Model", side_effect=AssertionError),
            patch("dizione.engine.Homographs", side_effect=AssertionError),
        ):
            comparison = Comparison.from_bundle(self.data, self.lexicon)
            self.assertEqual(dizione._default.aligner.table, {})
            for mode in comparison.models:
                sample = comparison.say("Hello!", "curious", mode)
                self.assertTrue(torch.isfinite(sample).all())
                self.assertTrue(torch.equal(sample, comparison.say("Hello!", "curious", mode)))
            with self.assertRaises(ValueError):
                comparison.say("Hello", "M2", "compact")

    def test_motion_loss_rejects_perfect_repetition_for_changing_target(self):
        t = torch.arange(4096) * torch.pi * 2 / 128
        wave = t.sin()[None].requires_grad_()
        ref = wave.detach() + 0.3 * (2 * t).sin()[None] * (t / 6).sin()
        hz = torch.full((1, 16), 187.5)
        args = (hz, torch.ones_like(hz), torch.tensor([16]), self.c)
        _, motion = cycle_loss(wave, ref, *args, measure_motion=True)
        self.assertGreater(motion.item(), 0.01)
        self.assertLess(cycle_loss(ref, ref, *args, measure_motion=True)[1].item(), 1e-6)
        motion.backward()
        self.assertTrue(torch.isfinite(wave.grad).all())

    def test_offline_training_resume_and_private_comparison(self):
        self.trust_fixture()
        corpus = self.student / "darian-tiny-voca-wide"
        annotations = corpus / "annotations"
        annotations.mkdir(parents=True)
        (corpus / "features").mkdir()
        (corpus / "config.json").write_text(json.dumps(self.c.to_dict()))
        (annotations / "annotations.json").write_text(
            json.dumps({"complete": True, "fingerprint": "fixture", "acoustic_root": "unused"})
        )
        splits = {}
        for split in ("train", "validation"):
            n = 24
            row = {
                "id": split,
                "tokens": [20] * n,
                "stress": [0] * n,
                "durations": [4] * n,
                "speaker": "curious",
                "text_hash": split,
                "annotation": "fixture",
                "frames": n * 4,
                "path": split + ".pt",
                "frontend": frontend_fingerprint(),
                "acoustic": self.c.acoustic_fingerprint,
            }
            dest = annotations / (split + ".jsonl")
            dest.write_text(json.dumps(row) + "\n")
            splits[split] = {"manifest_sha256": fingerprint(dest)}
            torch.save(
                {
                    "wave": 0.1 * torch.randn(96 * 256),
                    "mel": torch.randn(96, 80),
                    "prosody": torch.tensor([0.0, 1.0, -4.0]).repeat(96, 1),
                },
                corpus / "features" / row["path"],
            )
        (self.student / "wide-corpus-result.json").write_text(json.dumps({"splits": splits}))
        (self.student / "multirate-readings.txt").write_text("Hello world!\n")
        with (
            patch("train_project.HERE", self.student),
            patch("train_project.project_server") as serve,
            patch("fit_darian_windows.frontend_size", side_effect=AssertionError),
        ):
            run(self.student, 1, 0)
            run(self.student, 2, 0)
            self.assertEqual(serve.call_count, 2)
        out = self.student / "darian-project-motion-v1"
        recipe = torch.load(out / "last.pt", weights_only=True)["recipe"]
        self.assertTrue(recipe["project_only"])
        self.assertEqual(recipe["frontend_table_parameters"], 0)
        result = json.loads((out / "voice-00002-development.json").read_text())
        self.assertEqual(result["readings"], 1)
        self.assertIn("compact", result["cycle_motion_error"])
