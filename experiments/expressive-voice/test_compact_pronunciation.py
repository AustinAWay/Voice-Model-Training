import importlib.util
import unittest

from compact_pronunciation import normalize_text, pronounce, spelling_model
from student import ROOT, phrasing


class SpokenWords(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("dizione"),
        "Dizione is an optional inference dependency",
    )
    def test_numbers_survive_style_changes(self):
        text = normalize_text("[worried] It costs $5. [curious] At 6:30?")
        self.assertIn("five dollars", text)
        self.assertIn("six thirty", text)
        self.assertIn("[curious]", text)
        quoted = normalize_text("“Wait!” she said.")
        self.assertEqual(
            [mark for _, _, mark in phrasing(quoted, {"curious"}, pronounce)],
            ["!", "."],
        )

    @unittest.skipUnless(
        importlib.util.find_spec("dizione")
        and (ROOT / "tiny-voca-assets/phonemizer/g2p.npz").is_file(),
        "Requires local pronunciation assets",
    )
    def test_known_and_unlisted_words(self):
        self.assertEqual(pronounce("pocket"), "P AA K AH T")
        unseen = pronounce("scullery")
        self.assertLess(len(unseen.split()), 10)
        self.assertNotEqual(unseen, " ".join(pronounce(c) for c in "scullery"))
        self.assertNotRegex(unseen, r"[012]")
        self.assertEqual(
            next(phrasing("scullery", {"curious"}, pronounce))[0], unseen.split()
        )
        self.assertLess(spelling_model().parameters + 397_960, 5_000_000)


if __name__ == "__main__":
    unittest.main()
