"""Unit tests for Topo v0.2 hybrid score, alphabet seeding, and DP encode."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from topo_tokenizer import (
    SCORE_HYBRID,
    PreTokenizer,
    TopologicalTokenizer,
    TopologicalVocabBuilder,
)


class TestAlphabetSeeding(unittest.TestCase):
    def test_seeds_observed_chars(self) -> None:
        builder = TopologicalVocabBuilder(
            target_vocab_size=500,
            score_mode=SCORE_HYBRID,
            min_freq=1,
            seed_alphabet=True,
            version="0.2",
        )
        builder.fit(["hello world", "हिंदी"], show_progress=False)
        for ch in "helowrd":
            self.assertIn(ch, builder.vocab)
        # Devanagari characters from the second line should be seeded
        self.assertTrue(any("\u0900" <= ch <= "\u097F" for ch in builder.vocab))
        self.assertGreater(builder.alphabet_size, 0)


class TestHybridScoring(unittest.TestCase):
    def test_prefers_high_freq_over_rare_long(self) -> None:
        # "ab" appears often with branching; rare long junk once
        lines = ["abx aby abz "] * 50 + ["qqqqqqqqqqqq rarebranchingxyz"]
        builder = TopologicalVocabBuilder(
            target_vocab_size=400,
            score_mode=SCORE_HYBRID,
            min_freq=5,
            seed_alphabet=True,
            version="0.2",
        )
        builder.fit(lines, show_progress=False)
        tops = [c["surface"] for c in builder.top_candidates(20)]
        self.assertTrue(
            any(s.startswith("ab") or s == "ab" for s in tops),
            msg=f"top={tops}",
        )
        rare = "rarebranchingxyz"
        surfaces = {s for s, _ in builder.candidate_scores}
        if rare in surfaces:
            rare_rank = next(i for i, (s, _) in enumerate(builder.candidate_scores) if s == rare)
            ab_ranks = [i for i, (s, _) in enumerate(builder.candidate_scores) if s == "ab"]
            if ab_ranks:
                self.assertLess(ab_ranks[0], rare_rank)


class TestDPEncode(unittest.TestCase):
    def test_dp_uses_fewer_or_equal_tokens_vs_greedy(self) -> None:
        builder = TopologicalVocabBuilder(
            target_vocab_size=500,
            score_mode=SCORE_HYBRID,
            min_freq=1,
            seed_alphabet=True,
            version="0.2",
        )
        corpus = [
            "unreadable unbreakable unshakeable",
            "readability breakability",
            "learning learning learning",
        ]
        builder.fit(corpus, show_progress=False)
        text = "unbreakability learning"
        dp = TopologicalTokenizer(
            builder.vocab,
            frequencies=builder.token_frequencies,
            encode_mode="dp",
        )
        greedy = TopologicalTokenizer(
            builder.vocab,
            frequencies=builder.token_frequencies,
            encode_mode="greedy",
        )
        self.assertLessEqual(len(dp.encode(text)), len(greedy.encode(text)))

    def test_roundtrip_and_low_byte_rate_on_covered_text(self) -> None:
        builder = TopologicalVocabBuilder(
            target_vocab_size=500,
            score_mode=SCORE_HYBRID,
            min_freq=1,
            seed_alphabet=True,
            version="0.2",
        )
        builder.fit(["hello hello world", "testing 123"], show_progress=False)
        tok = TopologicalTokenizer(
            builder.vocab,
            frequencies=builder.token_frequencies,
            encode_mode="dp",
        )
        text = "hello world"
        self.assertTrue(tok.roundtrip_ok(text))
        ids = tok.encode(text)
        rate = tok.byte_token_count(ids) / max(len(ids), 1)
        self.assertLess(rate, 0.05)

    def test_save_load_dp_mode(self) -> None:
        builder = TopologicalVocabBuilder(
            target_vocab_size=400,
            score_mode=SCORE_HYBRID,
            min_freq=1,
            seed_alphabet=True,
            version="0.2",
        )
        builder.fit(["abc abc abd"], show_progress=False)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "vocab.json"
            builder.save(path)
            tok = TopologicalTokenizer.load(path)
            self.assertEqual(tok.encode_mode, "dp")
            self.assertTrue(tok.roundtrip_ok("abc abd"))
            self.assertIn("a", tok.vocab)


class TestHybridScoreFormula(unittest.TestCase):
    def test_formula_matches_definition(self) -> None:
        # Manual: surface "ab" with freq F and entropy H → F * log2(1+H) * 2
        builder = TopologicalVocabBuilder(
            target_vocab_size=400,
            score_mode=SCORE_HYBRID,
            min_freq=1,
            seed_alphabet=True,
            version="0.2",
        )
        builder.fit(["abx", "aby", "abz"], show_progress=False)
        # Find "ab" candidate
        ab = next((s, sc) for s, sc in builder.candidate_scores if s == "ab")
        node = builder.trie.root.children["a"].children["b"]
        h = builder.trie.calculate_entropy(node)
        expected = node.frequency * math.log2(1.0 + h) * 2.0
        self.assertAlmostEqual(ab[1], expected, places=6)


if __name__ == "__main__":
    unittest.main()
