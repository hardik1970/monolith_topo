"""Forward character trie with follower branching entropy."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict


class TrieNode:
    __slots__ = ("children", "follower_counts", "frequency")

    def __init__(self) -> None:
        self.children: Dict[str, TrieNode] = {}
        self.follower_counts: Dict[str, int] = defaultdict(int)
        self.frequency: int = 0


class BranchingTrie:
    """Tracks subword prefixes and succeeding-character distributions."""

    def __init__(self, max_depth: int = 12) -> None:
        self.root = TrieNode()
        self.max_depth = max_depth

    def insert(self, word: str) -> None:
        n = len(word)
        for i in range(n):
            current = self.root
            window_end = min(i + self.max_depth, n)
            for j in range(i, window_end):
                char = word[j]
                if char not in current.children:
                    current.children[char] = TrieNode()
                current = current.children[char]
                current.frequency += 1
                if j + 1 < n:
                    current.follower_counts[word[j + 1]] += 1

    def calculate_entropy(self, node: TrieNode) -> float:
        total = sum(node.follower_counts.values())
        if total < 2:
            return 0.0
        entropy = 0.0
        for count in node.follower_counts.values():
            p = count / total
            entropy -= p * math.log2(p)
        return entropy
