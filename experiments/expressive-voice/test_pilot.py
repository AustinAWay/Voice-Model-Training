import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pilot
import review


class Audition(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.calls=[]
        self.rate=Decimal(".08")

    def fetch(self,voice,text):
        self.calls.append(text)
        return b"\x01\x00"*3000, "fixture", "1"

    def generate(self, limit, fetch=None):
        with contextlib.redirect_stdout(io.StringIO()):
            pilot.generate(self.root,"voice",self.rate,limit,fetch or self.fetch)

    def test_resume_identity_and_corruption(self):
        self.generate(1)
        self.generate(120)
        self.generate(120)
        self.assertEqual(len(self.calls),120)
        config,rows,run=review.package(self.root)
        for n in (1,2,3):
            review.ballot(self.root,rows,run,n)
        html=(self.root/"listener-1.html").read_text()
        self.assertNotIn('"cue":',html)
        self.assertNotIn(rows[0]['text'],html)
        (self.root/rows[0]['audio']).write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            self.generate(1)
        self.assertEqual(len(self.calls),120)

    def test_ambiguous_request_and_cap(self):
        with self.assertRaises(TimeoutError):
            self.generate(1,lambda *args: (_ for _ in ()).throw(TimeoutError()))
        with self.assertRaisesRegex(ValueError,"uncertain"):
            self.generate(1)
        self.assertFalse(self.calls)
        with tempfile.TemporaryDirectory() as d, patch.object(pilot,"CAP",1):
            self.root=Path(d)
            with self.assertRaisesRegex(ValueError,"exceed"):
                self.generate(1)
            self.assertFalse(self.calls)

    def test_score_and_split(self):
        self.generate(120)
        cfg,rows,run=review.package(self.root)
        eligible=[r for r in rows if r["split"]!="test"]
        self.assertEqual(len(eligible),105)
        paths=[]
        for n in (1,2,3):
            answers={review.token(run,r["id"]):dict(cue=r["cue"],naturalness=5,words_ok=True) for r in eligible}
            answers[review.token(run,eligible[0]["id"])]["words_ok"]=False
            p=self.root/f'{n}.json'
            p.write_text(json.dumps(dict(listener=n,run=run,answers=answers)))
            paths.append(p)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            review.score(self.root,cfg,rows,run,[paths[0]]*3)
        with contextlib.redirect_stdout(io.StringIO()):
            review.score(self.root,cfg,rows,run,paths)
        self.assertEqual(json.loads((self.root/"ratings-summary.json").read_text())["approved"],104)
        for split in ("train","dev"):
            exported=[json.loads(line) for line in (self.root/f"approved-{split}.jsonl").read_text().splitlines()]
            self.assertTrue(exported)
            self.assertTrue(all(r["split"]==split and r["id"]!=eligible[0]["id"] for r in exported))


if __name__=="__main__":
    unittest.main()
