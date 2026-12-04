import unittest

from student import features, phrase_context, phrasing


class AcousticContext(unittest.TestCase):
    def test_emotion_changes_keep_neighboring_sounds_in_the_same_phrase(self):
        cues = {"curious","worried"}
        plain = list(phrasing("Did you see it? I did.", cues))
        redundant = list(phrasing("Did you [curious] see it? I did.", cues))
        mixed = list(phrasing("Did you [worried] see it? I did.", cues))
        self.assertEqual(plain, redundant)
        self.assertEqual([r[0] for r in plain], [r[0] for r in mixed])
        self.assertEqual([r[2] for r in mixed], ["?", "."])
        self.assertEqual(set(mixed[0][1]), cues)

    def test_cached_chapter_chunks_have_the_same_context_as_separate_inference_phrases(self):
        left = features(["K", "AE", "T"], ["amused"] * 3)
        right = features(["D", "AO", "G"], ["curious"] * 3)
        together = phrase_context(left + right)
        self.assertEqual(together, phrase_context(left) + phrase_context(right))
        self.assertEqual(together[0]["next_two"], "T")
        self.assertEqual(together[3]["previous_two"], "SIL")
        self.assertEqual(together[3]["start_distance"], 0)
