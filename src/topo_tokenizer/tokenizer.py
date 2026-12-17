"""Greedy and min-token DP encoders with UTF-8 byte fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .pretokenizer import PreTokenizer


@dataclass
class _TrieNode:
    children: dict[str, "_TrieNode"] = field(default_factory=dict)
    token_id: Optional[int] = None
    frequency: int = 0
    length: int = 0


def build_vocab_trie(
    vocab: Dict[str, int],
    frequencies: Dict[str, int],
) -> _TrieNode:
    root = _TrieNode()
    for surface, tid in vocab.items():
        if surface.startswith("<"):
            continue
        if not surface:
            continue
        cur = root
        for ch in surface:
            if ch not in cur.children:
                cur.children[ch] = _TrieNode()
            cur = cur.children[ch]
        cur.token_id = tid
        cur.frequency = int(frequencies.get(surface, 0))
        cur.length = len(surface)
    return root


def find_matches(trie: _TrieNode, text: str, start: int) -> list[tuple[int, int, int, int]]:
    """Returns (end_index, token_id, length, frequency)."""
    out: list[tuple[int, int, int, int]] = []
    cur = trie
    i = start
    n = len(text)
    while i < n and text[i] in cur.children:
        cur = cur.children[text[i]]
        i += 1
        if cur.token_id is not None:
            out.append((i, cur.token_id, cur.length, cur.frequency))
    return out


class TopologicalTokenizer:
    def __init__(
        self,
        vocab: Dict[str, int],
        *,
        pretok: Optional[PreTokenizer] = None,
        max_len: Optional[int] = None,
        frequencies: Optional[Dict[str, int]] = None,
        encode_mode: str = "greedy",
    ) -> None:
        self.vocab = dict(vocab)
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        self.pretokenizer = pretok or PreTokenizer()
        self.frequencies = dict(frequencies or {})
        self.encode_mode = encode_mode
        if max_len is not None:
            self.max_len = max_len
        else:
            self.max_len = max(
                (len(k) for k in self.vocab if not k.startswith("<")),
                default=1,
            )
        self.unk_id = self.vocab.get("<unk>", 1)
        self.pad_id = self.vocab.get("<pad>", 0)
        self._trie = build_vocab_trie(self.vocab, self.frequencies)

    @classmethod
    def load(cls, path: Path | str) -> "TopologicalTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = {k: int(v) for k, v in data["token_to_id"].items()}
        max_len = int(data.get("max_len") or 1)
        freqs_raw = data.get("token_frequencies") or {}
        frequencies = {k: int(v) for k, v in freqs_raw.items()}
        encode_mode = str(data.get("encode_mode") or "greedy")
        # v0.2 hybrid defaults to dp
        if data.get("version") == "0.2" and "encode_mode" not in data:
            encode_mode = "dp"
        return cls(
            vocab,
            max_len=max_len,
            frequencies=frequencies,
            encode_mode=encode_mode,
        )

    def encode(self, text: str) -> List[int]:
        chunks = self.pretokenizer.split(text)
        token_ids: List[int] = []
        for chunk in chunks:
            if self.encode_mode == "dp":
                token_ids.extend(self._encode_chunk_dp(chunk))
            else:
                token_ids.extend(self._encode_chunk_greedy(chunk))
        return token_ids

    def _byte_ids_for_char(self, ch: str) -> List[int]:
        return [self.vocab[f"<byte_{b}>"] for b in ch.encode("utf-8")]

    def _encode_chunk_greedy(self, chunk: str) -> List[int]:
        token_ids: List[int] = []
        i = 0
        n = len(chunk)
        while i < n:
            matched = False
            for length in range(min(self.max_len, n - i), 0, -1):
                sub = chunk[i : i + length]
                if sub in self.vocab:
                    token_ids.append(self.vocab[sub])
                    i += length
                    matched = True
                    break
            if not matched:
                token_ids.extend(self._byte_ids_for_char(chunk[i]))
                i += 1
        return token_ids

    def _encode_chunk_dp(self, chunk: str) -> List[int]:
        n = len(chunk)
        if n == 0:
            return []

        best: list[Optional[tuple[int, int, int]]] = [None] * (n + 1)
        back: list[Optional[tuple[int, list[int]]]] = [None] * (n + 1)
        best[0] = (0, 0, 0)

        for start in range(n):
            if best[start] is None:
                continue
            matches = find_matches(self._trie, chunk, start)
            base_count = best[start][0]

            if matches:
                for end, tid, length, freq in matches:
                    key = (base_count + 1, -length, -freq)
                    if best[end] is None or key < best[end]:
                        best[end] = key
                        back[end] = (start, [tid])
            else:
                # Last resort: UTF-8 bytes for one character
                byte_ids = self._byte_ids_for_char(chunk[start])
                end = start + 1
                key = (base_count + len(byte_ids), -1, 0)
                if best[end] is None or key < best[end]:
                    best[end] = key
                    back[end] = (start, byte_ids)

        if best[n] is None:
            # Defensive: byte-encode entire chunk
            out: List[int] = []
            for ch in chunk:
                out.extend(self._byte_ids_for_char(ch))
            return out

        pieces: List[list[int]] = []
        pos = n
        while pos > 0:
            prev, ids = back[pos]  # type: ignore[misc]
            pieces.append(ids)
            pos = prev
        pieces.reverse()
        flat: List[int] = []
        for ids in pieces:
            flat.extend(ids)
        return flat

    def decode(self, token_ids: Iterable[int]) -> str:
        bytes_buffer = bytearray()
        parts: List[str] = []

        def flush_bytes() -> None:
            nonlocal bytes_buffer
            if bytes_buffer:
                parts.append(bytes_buffer.decode("utf-8", errors="replace"))
                bytes_buffer = bytearray()

        for tid in token_ids:
            token = self.inverse_vocab.get(int(tid), "<unk>")
            if token.startswith("<byte_") and token.endswith(">"):
                try:
                    b_val = int(token[len("<byte_") : -1])
                except ValueError:
                    continue
                bytes_buffer.append(b_val)
            elif token in ("<pad>", "<unk>", "<bos>", "<eos>"):
                continue
            else:
                flush_bytes()
                parts.append(token)

        flush_bytes()
        return "".join(parts)

    def roundtrip_ok(self, text: str) -> bool:
        norm = self.pretokenizer.normalize(text)
        return self.decode(self.encode(norm)) == norm

    def byte_token_count(self, token_ids: Iterable[int]) -> int:
        n = 0
        for tid in token_ids:
            tok = self.inverse_vocab.get(int(tid), "")
            if tok.startswith("<byte_") and tok.endswith(">"):
                n += 1
        return n
