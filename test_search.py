"""Run with python -m unittest -v. Set STUDIO_MODEL for the integration tests."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import search

SAMPLE = Path(__file__).with_name("examples.json")


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "catalog.json"

    def test_bom(self):
        self.path.write_text(SAMPLE.read_text(encoding="utf8"), encoding="utf-8-sig")
        self.assertEqual(len(search.read_catalog(self.path)), 8)

    def test_invalid_rows(self):
        record = search.read_catalog(SAMPLE)[0]
        for rows in ([], {}, [1], [{}], [dict(record, title="  ")],
                     [dict(record, description=42)], [dict(record, path="other")], [record, record]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.path.write_text(json.dumps(rows), encoding="utf8")
                search.read_catalog(self.path)


class LexicalTests(unittest.TestCase):
    def setUp(self):
        self.rows = search.read_catalog(SAMPLE)
        self.finder = search.Finder(self.rows)

    def test_chinese_bigrams(self):
        self.assertEqual(search.terms("租约租约")["租约"], 2)
        self.assertEqual(self.finder.rank("租金")[0]["id"], "rent")

    def test_no_overlap(self):
        self.assertEqual(self.finder.rank("xyzzy"), [])
        self.assertEqual(self.finder.rank("!!!"), [])

    def test_unicode_and_ties(self):
        rows = [dict(id=key, title="SaaS", description="demo") for key in ("z", "a")]
        self.assertEqual([r["id"] for r in search.Finder(rows).rank("ＳＡＡＳ")], ["z", "a"])

    def test_limit_and_blank_query(self):
        for args in [("", 1), (" ", 1), ("x", 0), ("x", -1)]:
            with self.assertRaises(ValueError):
                self.finder.rank(*args)
        self.assertEqual(len(self.finder.rank("理", 1)), 1)

    def test_results_do_not_mutate_catalog(self):
        self.finder.rank("租金")[0]["title"] = "other"
        self.assertEqual(self.finder.rank("租金")[0]["title"], "租约日历")
        self.assertNotIn("score", self.rows[1])

    def test_json_mode(self):
        out = StringIO()
        with patch.object(sys, "argv", ["search.py", "--json", "租金", "还书"]), redirect_stdout(out):
            search.main()
        result = json.loads(out.getvalue())
        self.assertEqual(result["mode"], "lexical")
        self.assertEqual([m["results"][0]["id"] for m in result["matches"]], ["rent", "library"])

    def test_invalid_query_exit(self):
        with patch.object(sys, "argv", ["search.py", ""]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as error:
                search.main()
        self.assertEqual(error.exception.code, 2)


@unittest.skipUnless(os.environ.get("STUDIO_MODEL"), "set STUDIO_MODEL for local BGE tests")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.finder = search.Finder(search.read_catalog(SAMPLE), os.environ["STUDIO_MODEL"])

    def test_normalized_cls(self):
        vector = self.finder.model.embed("店员验票")
        self.assertEqual(vector.shape, (512,))
        self.assertAlmostEqual(float(vector @ vector), 1.0, places=5)

    def test_expected_first_hits(self):
        for q, expected in [("店员验票", "gate"), ("帮房东催租", "rent"),
                            ("工厂排污台账", "eco"), ("我想预约剪头发", "salon"),
                            ("买苹果送到家", "fruit"), ("修理坏掉的机器", "repair"),
                            ("还书日期", "library"), ("看参展商在哪里", "floor")]:
            with self.subTest(query=q):
                self.assertEqual(self.finder.rank(q, 1)[0]["id"], expected)

    def test_identical_document(self):
        item = self.finder.records[0]
        hit = self.finder.rank(item["title"] + "。" + item["description"])[0]
        self.assertAlmostEqual(hit["score"], 1.0, places=4)

    def test_invalid_checkpoint(self):
        from semantic import weights
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "broken"
            for contents in (b"", b"\xff" * 8):
                file.write_bytes(contents)
                with self.assertRaises(ValueError):
                    weights(file)


if __name__ == "__main__":
    unittest.main()
