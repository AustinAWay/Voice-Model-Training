import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from darian_listening_gate import alignment_cost, describe, distances, match
from darian_promotion import (
    RULE,
    SPLITS,
    digest,
    qualifies,
    require_qualified,
    runtime_digest,
)


class ListeningTest(unittest.TestCase):
    def test_waveform_gain_and_polarity(self):
        t = np.arange(24000) / 24000
        wave = np.sin(2 * np.pi * 185 * t) + 0.3 * np.sin(2 * np.pi * 370 * t + 0.45)
        ref = describe(wave)
        errors = distances(ref, describe(-0.2 * wave), np.arange(10, 88), True)
        np.testing.assert_allclose(errors, 0, atol=1e-6)

    def test_different_durations_against_scalar_dtw(self):
        rng = np.random.default_rng(11)
        for m, n in ((20, 31), (25, 19), (35, 35)):
            a, b = (dict(shape=rng.normal(size=(k, 5))) for k in (m, n))
            cost = alignment_cost(a, b)
            expected = np.full((m + 1, n + 1), np.inf)
            expected[0, 0] = 0
            back = np.zeros((m, n), int)
            for i in range(m):
                for j in range(n):
                    choices = [
                        expected[i, j],
                        expected[i, j + 1] + 0.09,
                        expected[i + 1, j] + 0.09,
                    ]
                    back[i, j] = np.argmin(choices)
                    expected[i + 1, j + 1] = min(choices) + cost[i, j]
            hits = [[] for _ in range(m)]
            i, j = m - 1, n - 1
            while i >= 0 and j >= 0:
                hits[i].append(j)
                step = back[i, j]
                i -= int(step != 2)
                j -= int(step != 1)
            np.testing.assert_array_equal(
                match(a, b, False), [int(np.median(row)) for row in hits]
            )

    def test_cutoffs_and_invalid_data(self):
        matched = [[0.6, 0.1]] * 22 + [[1, 0.9]] * 2
        free = [[1.0, 1.0, 0.1, 0.9]] * 9 + [[1.2, 1.0, 0.9, 0.1]] * 3
        self.assertTrue(qualifies(matched, free))
        self.assertFalse(qualifies(matched, free[1:]))
        self.assertFalse(qualifies(matched[:-3] + [[1, 0.9]] * 3, free))
        self.assertFalse(qualifies([[np.nan, 1]], free))

    def test_receipt_required_and_bound_to_weights_and_splits(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            weights = base / "renderer.pt"
            weights.write_bytes(b"candidate")
            (base / "voice.pt").write_bytes(b"voice")
            with self.assertRaises(ValueError):
                require_qualified(weights, base)
            report = dict(
                rule=RULE,
                base=digest(base / "voice.pt"),
                weights=digest(weights),
                runtime=runtime_digest(base),
            )
            for name, (a, f) in SPLITS.items():
                report[name] = dict(
                    matched=[[0.3, 0.8]] * a,
                    free=[[1, 1, 0.9, 0.9]] * f,
                    free_ids=[f"{name}-{i}" for i in range(f)],
                    intelligibility=dict(words=50, baseline_edits=2, candidate_edits=2),
                )

            def save():
                weights.with_suffix(".listening.json").write_text(json.dumps(report))

            save()
            require_qualified(weights, base)
            report["confirmation"]["intelligibility"]["candidate_edits"] = 3
            save()
            with self.assertRaises(ValueError):
                require_qualified(weights, base)
            report["confirmation"]["intelligibility"]["candidate_edits"] = 1
            report["confirmation"]["free_ids"][0] = "development-0"
            save()
            with self.assertRaises(ValueError):
                require_qualified(weights, base)
            weights.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "match"):
                require_qualified(weights, base)
