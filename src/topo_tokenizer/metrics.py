"""Evaluation metrics for topological tokenizer (WF, BpT, Parity Gap)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Protocol, runtime_checkable

from .pretokenizer import PreTokenizer


@runtime_checkable
class EncoderProtocol(Protocol):
    def encode(self, text: str) -> list[int]: ...


@runtime_checkable
class ByteAwareEncoder(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def byte_token_count(self, token_ids: Iterable[int]) -> int: ...


def evaluate_lines(
    tokenizer: EncoderProtocol,
    lines: Iterable[str],
    *,
    pretok: PreTokenizer | None = None,
) -> dict[str, Any]:
    """
    Aggregate metrics over lines.

    WF = total tokens / total whitespace-separated words
    BpT = total UTF-8 bytes / total tokens
    byte_token_rate = byte-fallback ids / total tokens (if tokenizer supports it)
    """
    pretok = pretok or PreTokenizer()
    total_tokens = 0
    total_words = 0
    total_bytes = 0
    total_byte_toks = 0
    line_count = 0
    track_bytes = hasattr(tokenizer, "byte_token_count")

    for line in lines:
        line = line.rstrip("\n\r")
        if not line:
            continue
        text = pretok.normalize(line)
        words = text.split()
        if not words:
            continue
        ids = tokenizer.encode(text)
        n_tok = len(ids)
        if n_tok == 0:
            continue
        line_count += 1
        total_tokens += n_tok
        total_words += len(words)
        total_bytes += len(text.encode("utf-8"))
        if track_bytes:
            total_byte_toks += tokenizer.byte_token_count(ids)  # type: ignore[attr-defined]

    wf = total_tokens / total_words if total_words else 0.0
    bpt = total_bytes / total_tokens if total_tokens else 0.0
    out: dict[str, Any] = {
        "lines": line_count,
        "tokens": total_tokens,
        "words": total_words,
        "utf8_bytes": total_bytes,
        "wf": wf,
        "bpt": bpt,
    }
    if track_bytes:
        out["byte_tokens"] = total_byte_toks
        out["byte_token_rate"] = total_byte_toks / total_tokens if total_tokens else 0.0
    return out


def summarize_metrics(per_language: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not per_language:
        return {"wf": 0.0, "bpt": 0.0, "languages": []}
    wfs = [m["wf"] for m in per_language.values()]
    bpts = [m["bpt"] for m in per_language.values()]
    summary: dict[str, Any] = {
        "wf": sum(wfs) / len(wfs),
        "bpt": sum(bpts) / len(bpts),
        "languages": list(per_language.keys()),
    }
    rates = [m["byte_token_rate"] for m in per_language.values() if "byte_token_rate" in m]
    if rates:
        summary["byte_token_rate"] = sum(rates) / len(rates)
    return summary


def parity_gaps(per_language: dict[str, dict[str, Any]], english_key: str = "en") -> dict[str, float]:
    if english_key not in per_language:
        return {}
    en_wf = per_language[english_key]["wf"]
    if en_wf <= 0:
        return {lang: 0.0 for lang in per_language}
    return {lang: m["wf"] / en_wf for lang, m in per_language.items()}
