"""Unit tests for Topo v0.1 branching-entropy tokenizer."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from topo_tokenizer import (
    BranchingTrie,
    PreTokenizer,
    TopologicalTokenizer,
    TopologicalVocabBuilder,
)
from topo_tokenizer.vocab import SPECIAL_TOKENS


class TestPreTokenizer(unittest.TestCase):
    def test_nfkc_normalize(self) -> None:
        pretok = PreTokenizer()
        # ﬁ (U+FB01) → fi under NFKC
        self.assertEqual(pretok.normalize("ﬁ"), "fi")

    def test_split_keeps_chunks(self) -> None:
        chunks = PreTokenizer().split("hello, world")
        self.assertIn("hello", chunks)
        self.assertIn(",", chunks)


class TestBranchingTrie(unittest.TestCase):
    def test_entropy_uniform_two_followers(self) -> None:
        trie = BranchingTrie(max_depth=8)
        trie.insert("ab")
        trie.insert("ac")
        node = trie.root.children["a"]
        # followers b and c once each → entropy 1.0
        self.assertAlmostEqual(trie.calculate_entropy(node), 1.0)

    def test_entropy_zero_when_single_follower(self) -> None:
        trie = BranchingTrie(max_depth=8)
        trie.insert("ab")
        trie.insert("ab")
        node = trie.root.children["a"]
        self.assertEqual(trie.calculate_entropy(node), 0.0)

    def test_entropy_formula(self) -> None:
        trie = BranchingTrie(max_depth=8)
        for _ in range(3):
            trie.insert("ax")
        for _ in range(1):
            trie.insert("ay")
        node = trie.root.children["a"]
        expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(trie.calculate_entropy(node), expected)


class TestVocabBuilder(unittest.TestCase):
    def test_vocab_layout_specials_and_bytes(self) -> None:
        corpus = [
            "unreadable unbreakable unshakeable",
            "readability breakability shakeability",
            "deep learning artificial intelligence",
        ]
        builder = TopologicalVocabBuilder(target_vocab_size=500, max_subword_len=12)
        builder.fit(corpus, show_progress=False)

        for i, tok in enumerate(SPECIAL_TOKENS):
            self.assertEqual(builder.vocab[tok], i)
        for b in range(256):
            self.assertEqual(builder.vocab[f"<byte_{b}>"], 4 + b)
        self.assertGreaterEqual(len(builder.vocab), 4 + 256)
        self.assertLessEqual(len(builder.vocab), 500)
        self.assertTrue(any(len(t) > 1 and not t.startswith("<") for t in builder.vocab))

    def test_save_load_roundtrip_meta(self) -> None:
        builder = TopologicalVocabBuilder(target_vocab_size=400)
        builder.fit(["unbreakable readability learning"], show_progress=False)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "vocab.json"
            builder.save(path)
            loaded = TopologicalVocabBuilder.load_vocab_map(path)
            self.assertEqual(loaded, builder.vocab)


class TestTokenizer(unittest.TestCase):
    def setUp(self) -> None:
        corpus = [
            "unreadable unbreakable unshakeable",
            "readability breakability shakeability",
            "deep learning artificial intelligence system architecture",
            "मशीन लर्निंग और आर्टिफिशियल इंटेलिजेंस",
        ]
        self.builder = TopologicalVocabBuilder(target_vocab_size=300, max_subword_len=12)
        self.builder.fit(corpus, show_progress=False)
        self.tok = TopologicalTokenizer(self.builder.vocab)

    def test_roundtrip_ascii(self) -> None:
        text = "unbreakability and learning"
        self.assertTrue(self.tok.roundtrip_ok(text))
        self.assertEqual(self.tok.decode(self.tok.encode(text)), PreTokenizer().normalize(text))

    def test_byte_fallback_unseen(self) -> None:
        # Character unlikely in toy English/Hindi corpus structural covers
        text = "🚀"
        ids = self.tok.encode(text)
        self.assertTrue(ids)
        # Should use byte tokens for the emoji
        surfaces = [self.tok.inverse_vocab[i] for i in ids]
        self.assertTrue(any(s.startswith("<byte_") for s in surfaces))
        self.assertEqual(self.tok.decode(ids), text)

    def test_structural_prefers_branching_spans(self) -> None:
        # "un" / "ability"-style prefixes should appear among top candidates
        tops = [c["surface"] for c in self.builder.top_candidates(100)]
        joined = " ".join(tops)
        self.assertTrue(
            any(s in tops for s in ("un", "ability", "break", "read", "ing", "le")),
            msg=f"unexpected top candidates: {tops[:20]}",
        )


if __name__ == "__main__":
    unittest.main()
