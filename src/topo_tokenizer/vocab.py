"""Vocabulary construction from branching-entropy / hybrid scores."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable=None, **kwargs):
            self._iterable = iterable

        def __iter__(self):
            if self._iterable is None:
                return iter(())
            return iter(self._iterable)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def update(self, n=1):
            pass

from .pretokenizer import PreTokenizer
from .trie import BranchingTrie, TrieNode

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

# v0.1 pure entropy; v0.2 hybrid mass × branching
SCORE_ENTROPY_LEN = "entropy_len"
SCORE_HYBRID = "hybrid"


class TopologicalVocabBuilder:
    def __init__(
        self,
        target_vocab_size: int = 10_000,
        max_subword_len: int = 12,
        min_score: float = 0.1,
        length_power: float = 1.2,
        *,
        score_mode: str = SCORE_ENTROPY_LEN,
        min_freq: int = 5,
        seed_alphabet: bool = False,
        version: str = "0.1",
    ) -> None:
        self.target_vocab_size = target_vocab_size
        self.max_subword_len = max_subword_len
        self.min_score = min_score
        self.length_power = length_power
        self.score_mode = score_mode
        self.min_freq = min_freq
        self.seed_alphabet = seed_alphabet
        self.version = version
        self.trie = BranchingTrie(max_depth=max_subword_len)
        self.special_tokens = list(SPECIAL_TOKENS)
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.token_frequencies: Dict[str, int] = {}
        self.candidate_scores: List[Tuple[str, float]] = []
        self.alphabet_size = 0
        self._char_freqs: Dict[str, int] = {}

    def fit(
        self,
        corpus: Iterable[str],
        *,
        pretok: Optional[PreTokenizer] = None,
        show_progress: bool = True,
        progress_desc: str = "Building trie",
    ) -> "TopologicalVocabBuilder":
        pretok = pretok or PreTokenizer()
        lines = corpus
        if show_progress:
            lines = tqdm(corpus, desc=progress_desc)
        for text in lines:
            if not text:
                continue
            for token in pretok.split(text.rstrip("\n\r")):
                if token:
                    self.trie.insert(token)

        self._char_freqs = self._collect_char_frequencies()
        candidates = self._collect_structural_candidates()
        candidates.sort(key=lambda x: x[1], reverse=True)
        self.candidate_scores = candidates
        self._build_vocab_table(candidates)
        return self

    def _collect_char_frequencies(self) -> Dict[str, int]:
        out: Dict[str, int] = {}

        def walk(node: TrieNode, prefix: str) -> None:
            if len(prefix) == 1:
                out[prefix] = node.frequency
            for ch, child in node.children.items():
                walk(child, prefix + ch)

        walk(self.trie.root, "")
        return out

    def _score_structural(self, surface: str, node: TrieNode) -> Optional[float]:
        freq = node.frequency
        entropy = self.trie.calculate_entropy(node)
        length = len(surface)
        if self.score_mode == SCORE_HYBRID:
            if length < 2 or freq < self.min_freq:
                return None
            return freq * math.log2(1.0 + entropy) * float(length)
        # entropy_len (v0.1)
        if length <= 1:
            return None
        score = entropy * (length ** self.length_power)
        if score <= self.min_score:
            return None
        return score

    def _collect_structural_candidates(self) -> List[Tuple[str, float]]:
        candidates: List[Tuple[str, float]] = []

        def dfs(node: TrieNode, current_prefix: str) -> None:
            if current_prefix:
                scored = self._score_structural(current_prefix, node)
                if scored is not None:
                    candidates.append((current_prefix, scored))
            for char, child in node.children.items():
                dfs(child, current_prefix + char)

        dfs(self.trie.root, "")
        return candidates

    def _reserve_specials_and_bytes(self) -> int:
        self.vocab = {}
        self.token_frequencies = {}
        for idx, token in enumerate(self.special_tokens):
            self.vocab[token] = idx
            self.token_frequencies[token] = 0
        byte_offset = len(self.special_tokens)
        for b in range(256):
            tok = f"<byte_{b}>"
            self.vocab[tok] = byte_offset + b
            self.token_frequencies[tok] = 0
        return len(self.vocab)

    def _build_vocab_table(self, candidates: List[Tuple[str, float]]) -> None:
        current_id = self._reserve_specials_and_bytes()
        self.alphabet_size = 0

        if self.seed_alphabet:
            chars = sorted(self._char_freqs.items(), key=lambda x: (-x[1], x[0]))
            for ch, freq in chars:
                if current_id >= self.target_vocab_size:
                    break
                if ch in self.vocab:
                    continue
                self.vocab[ch] = current_id
                self.token_frequencies[ch] = int(freq)
                current_id += 1
                self.alphabet_size += 1

        for subword, _score in candidates:
            if current_id >= self.target_vocab_size:
                break
            if subword in self.vocab:
                continue
            self.vocab[subword] = current_id
            # frequency from trie walk — store during candidate collection ideally
            self.token_frequencies[subword] = self._lookup_freq(subword)
            current_id += 1

        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

    def _lookup_freq(self, surface: str) -> int:
        node = self.trie.root
        for ch in surface:
            if ch not in node.children:
                return 0
            node = node.children[ch]
        return int(node.frequency)

    @property
    def structural_size(self) -> int:
        reserved = len(self.special_tokens) + 256 + self.alphabet_size
        return max(0, len(self.vocab) - reserved)

    def top_candidates(self, k: int = 50) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for surface, score in self.candidate_scores[:k]:
            out.append(
                {
                    "surface": surface,
                    "score": score,
                    "frequency": self.token_frequencies.get(surface, self._lookup_freq(surface)),
                    "in_vocab": surface in self.vocab,
                }
            )
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "score_mode": self.score_mode,
            "encode_mode": "dp" if self.score_mode == SCORE_HYBRID else "greedy",
            "target_vocab_size": self.target_vocab_size,
            "max_subword_len": self.max_subword_len,
            "min_score": self.min_score,
            "length_power": self.length_power,
            "min_freq": self.min_freq,
            "seed_alphabet": self.seed_alphabet,
            "special_tokens": self.special_tokens,
            "byte_id_start": len(self.special_tokens),
            "byte_id_end": len(self.special_tokens) + 255,
            "vocab_size": len(self.vocab),
            "alphabet_size": self.alphabet_size,
            "structural_size": self.structural_size,
            "max_len": max(
                (len(k) for k in self.vocab if not k.startswith("<")),
                default=1,
            ),
            "token_to_id": self.vocab,
            "token_frequencies": self.token_frequencies,
        }

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load_vocab_map(cls, path: Path | str) -> Dict[str, int]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return {k: int(v) for k, v in data["token_to_id"].items()}
