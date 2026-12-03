import unittest
import joblib
from reader_v4 import OUT
from segment_reader import segment_ranges, interpret

class SegmentReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(OUT/'scope.joblib')
        cls.stance = joblib.load(OUT/'stance-transfer.joblib')

    def test_greeting_stance_and_insult(self):
        text = 'Hello, I hate Morgan, and she sucks ass.'
        parts = interpret(self.model, self.stance, text)
        self.assertEqual([p['text'] for p in parts], ['Hello,', 'I hate Morgan,', 'and she sucks ass.'])
        self.assertFalse(parts[0]['emotions'])
        self.assertIn('dislike', parts[1]['emotions'])
        self.assertTrue({'anger','annoyance','disapproval'} & parts[2]['emotions'].keys())
        for p in parts:
            self.assertEqual(text[p['start']:p['end']], p['text'])
            self.assertEqual(interpret(self.model,self.stance,p['text'])[0]['scores'],p['scores'])

    def test_structural_boundaries(self):
        for text, expected in [
            ('I love tea and coffee.', ['I love tea and coffee.']),
            ('I bought bread, eggs, and milk.', ['I bought bread, eggs, and milk.']),
            ('I love you but fear losing you.', ['I love you','but fear losing you.']),
            ('Although I was scared, I went anyway.', ['Although I was scared,','I went anyway.']),
            ('No one called.\n\nI was relieved.', ['No one called.', 'I was relieved.']),
        ]:
            with self.subTest(text=text):
                self.assertEqual([text[a:b] for a,b in segment_ranges(text)],expected)

if __name__ == '__main__':
    unittest.main()
