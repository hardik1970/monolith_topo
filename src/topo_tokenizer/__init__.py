"""Topological Branching Entropy tokenizer (parallel to TokenGraph)."""

from .metrics import evaluate_lines, parity_gaps, summarize_metrics
from .pretokenizer import PreTokenizer
from .tokenizer import TopologicalTokenizer
from .trie import BranchingTrie, TrieNode
from .vocab import (
    SCORE_ENTROPY_LEN,
    SCORE_HYBRID,
    SPECIAL_TOKENS,
    TopologicalVocabBuilder,
)

__all__ = [
    "PreTokenizer",
    "TrieNode",
    "BranchingTrie",
    "SPECIAL_TOKENS",
    "SCORE_ENTROPY_LEN",
    "SCORE_HYBRID",
    "TopologicalVocabBuilder",
    "TopologicalTokenizer",
    "evaluate_lines",
    "summarize_metrics",
    "parity_gaps",
]

__version__ = "0.2.0"

DEFAULT_LANGS = ["en", "hi", "mr", "ta", "te", "kn"]
