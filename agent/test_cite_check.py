"""Unit tests for agent.cite_check."""
from __future__ import annotations

import unittest

from harness.answer import Answer
from harness.common import Corpus
from agent.cite_check import check


class TestCiteCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = Corpus()

    def test_valid_citations_preserved(self):
        ans = Answer(answer="Section 378 defines theft.", citations=["PPC-378"], abstain=False)
        out, flags = check(ans, {"PPC-378", "PPC-379"}, self.corpus)
        self.assertEqual(out.citations, ["PPC-378"])
        self.assertFalse(out.abstain)
        self.assertEqual(flags["n_ungrounded"], 0)
        self.assertEqual(flags["ungrounded"], [])
        self.assertEqual(flags["action"], "none")

    def test_versioned_allowed_matches_base_citation(self):
        ans = Answer(answer="Section 489F applies.", citations=["PPC-489F"], abstain=False)
        out, flags = check(ans, {"PPC-489F@2002-10-25"}, self.corpus)
        self.assertEqual(out.citations, ["PPC-489F"])
        self.assertEqual(flags["n_ungrounded"], 0)
        self.assertEqual(flags["action"], "none")

    def test_drops_only_ungrounded_keeps_valid_and_does_not_abstain(self):
        ans = Answer(
            answer="Section 378 and Section 302 apply.",
            citations=["PPC-378", "PPC-302"],
            abstain=False,
        )
        out, flags = check(ans, {"PPC-378"}, self.corpus)
        self.assertEqual(out.citations, ["PPC-378"])
        self.assertFalse(out.abstain)
        self.assertEqual(flags["ungrounded"], ["PPC-302"])
        self.assertEqual(flags["n_ungrounded"], 1)
        self.assertEqual(flags["action"], "dropped")

    def test_drops_nonexistent_corpus_id_even_if_in_allowed(self):
        ans = Answer(answer="Section 9999 applies.", citations=["PPC-9999"], abstain=False)
        out, flags = check(ans, {"PPC-9999"}, self.corpus)
        self.assertEqual(out.citations, [])
        self.assertFalse(out.abstain)
        self.assertEqual(flags["ungrounded"], ["PPC-9999"])
        self.assertEqual(flags["action"], "dropped")

    def test_empty_citations_abstain_unchanged(self):
        ans = Answer(answer="I am not sure.", citations=[], abstain=True)
        out, flags = check(ans, {"PPC-378"}, self.corpus)
        self.assertEqual(out.citations, [])
        self.assertTrue(out.abstain)
        self.assertEqual(flags["n_ungrounded"], 0)
        self.assertEqual(flags["action"], "none")


if __name__ == "__main__":
    unittest.main()
