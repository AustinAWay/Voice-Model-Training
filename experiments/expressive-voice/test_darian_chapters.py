"""The chapter corpus must preserve original labels, timing and sample rate."""
import tempfile
import unittest
import wave
from pathlib import Path

from prepare_darian_chapters import phrases, write_excerpt


class ChapterExcerptTest(unittest.TestCase):
    def test_skips_unmatched_words_and_keeps_case_and_punctuation(self):
        transcript = "We saw Mr. Brown outside the door. She paused. It opened all by itself."
        words = "we saw mr brown outside the door she waited it opened all by itself".split()
        heard = [(w, i*.30, i*.30+.23) for i, w in enumerate(words)]
        excerpts = list(phrases(transcript, heard))
        self.assertEqual([r[-1] for r in excerpts],
                         ["We saw Mr. Brown outside the door.", "It opened all by itself."])
        self.assertLessEqual(excerpts[0][3], heard[7][1])
        self.assertGreaterEqual(excerpts[1][2], heard[8][2])

    def test_excerpt_preserves_pcm_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            src, dst = (Path(directory)/name for name in ("src.wav", "clip.wav"))
            pcm = bytes(range(256)) * 375
            with wave.open(str(src), "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", ""))
                f.writeframes(pcm)
            with wave.open(str(src)) as f:
                write_excerpt(f, dst, .25, 1.5)
            with wave.open(str(dst)) as f:
                self.assertEqual((f.getframerate(), f.getsampwidth(), f.getnchannels()), (24000, 2, 1))
                self.assertEqual(f.readframes(f.getnframes()), pcm[12000:72000])


if __name__ == "__main__":
    unittest.main()
