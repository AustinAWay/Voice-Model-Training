import unittest

from student import features, phrase_context


class AcousticContext(unittest.TestCase):
    def test_cached_chapter_chunks_have_the_same_context_as_separate_inference_phrases(self):
        left = features(["K", "AE", "T"], ["amused"] * 3)
        right = features(["D", "AO", "G"], ["curious"] * 3)
        together = phrase_context(left + right)
        self.assertEqual(together, phrase_context(left) + phrase_context(right))
        self.assertEqual(together[0]["next_two"], "T")
        self.assertEqual(together[3]["previous_two"], "SIL")
        self.assertEqual(together[3]["start_distance"], 0)
