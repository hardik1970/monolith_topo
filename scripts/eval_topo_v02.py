#!/usr/bin/env python3
"""Evaluate Topo v0.2 vs BPE/Unigram baselines and optional v0.1 topo."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from topo_tokenizer import (
    DEFAULT_LANGS,
    TopologicalTokenizer,
    evaluate_lines,
    parity_gaps,
    summarize_metrics,
)
from topo_tokenizer.pretokenizer import PreTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Eval Topo v0.2 tokenizer")
    p.add_argument("--vocab", type=Path, default=ROOT / "artifacts" / "topo" / "v0.2" / "vocab.json")
    p.add_argument(
        "--vocab-v01",
        type=Path,
        default=ROOT / "artifacts" / "topo" / "v0.1" / "vocab.json",
    )
    p.add_argument("--corpus-dir", type=Path, default=ROOT / "data" / "corpus")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "topo" / "v0.2" / "metrics.json")
    p.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    p.add_argument("--roundtrip-sample", type=int, default=200)
    p.add_argument(
        "--baselines-dir",
        type=Path,
        default=ROOT / "artifacts" / "topo" / "v0.1" / "baselines",
    )
    return p.parse_args()


def load_valid_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


class _EncodeAdapter:
    def __init__(self, fn) -> None:
        self._fn = fn

    def encode(self, text: str) -> list[int]:
        return self._fn(text)


def eval_encoder(name: str, encode_fn, langs: list[str], corpus_dir: Path) -> dict[str, Any]:
    pretok = PreTokenizer()
    per_lang: dict[str, Any] = {}
    for lang in langs:
        path = corpus_dir / f"{lang}.valid.txt"
        if not path.exists():
            print(f"  skip missing {path}")
            continue
        lines = load_valid_lines(path)
        metrics = evaluate_lines(
            _EncodeAdapter(encode_fn),
            tqdm(lines, desc=f"{name}/{lang}", leave=False),
            pretok=pretok,
        )
        per_lang[lang] = metrics
    return {
        "per_language": per_lang,
        "macro": summarize_metrics(per_lang),
        "parity_gap": parity_gaps(per_lang),
    }


def eval_topo(name: str, tok: TopologicalTokenizer, langs: list[str], corpus_dir: Path) -> dict[str, Any]:
    pretok = PreTokenizer()
    per_lang: dict[str, Any] = {}
    for lang in langs:
        path = corpus_dir / f"{lang}.valid.txt"
        if not path.exists():
            continue
        lines = load_valid_lines(path)
        metrics = evaluate_lines(
            tok,
            tqdm(lines, desc=f"{name}/{lang}", leave=False),
            pretok=pretok,
        )
        per_lang[lang] = metrics
    return {
        "per_language": per_lang,
        "macro": summarize_metrics(per_lang),
        "parity_gap": parity_gaps(per_lang),
    }


def roundtrip_check(tok: TopologicalTokenizer, lines: list[str], sample: int) -> dict[str, Any]:
    checked = 0
    ok = 0
    for line in lines:
        if checked >= sample:
            break
        line = line.rstrip("\n\r")
        if not line:
            continue
        checked += 1
        if tok.roundtrip_ok(line):
            ok += 1
    return {"checked": checked, "ok": ok, "all_ok": checked > 0 and ok == checked}


def try_load_hf(path: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    if not path.exists():
        return None
    return Tokenizer.from_file(str(path))


def main() -> int:
    args = parse_args()
    if not args.vocab.exists():
        print(f"Missing vocab: {args.vocab}", file=sys.stderr)
        print("Run: python -u scripts/train_topo_v02.py", file=sys.stderr)
        return 1

    print("Evaluating Topo v0.2…")
    tok = TopologicalTokenizer.load(args.vocab)
    topo_block = eval_topo("topo_v02", tok, args.langs, args.corpus_dir)

    roundtrip: dict[str, Any] = {}
    for lang in args.langs:
        path = args.corpus_dir / f"{lang}.valid.txt"
        if not path.exists():
            continue
        roundtrip[lang] = roundtrip_check(tok, load_valid_lines(path), args.roundtrip_sample)

    vs_v01: dict[str, Any] = {}
    if args.vocab_v01.exists():
        print("Evaluating Topo v0.1 (comparison)…")
        tok01 = TopologicalTokenizer.load(args.vocab_v01)
        v01_block = eval_topo("topo_v01", tok01, args.langs, args.corpus_dir)
        vs_v01 = {
            "v01_macro_wf": v01_block["macro"]["wf"],
            "v02_macro_wf": topo_block["macro"]["wf"],
            "delta_macro_wf": topo_block["macro"]["wf"] - v01_block["macro"]["wf"],
            "v01_byte_token_rate": v01_block["macro"].get("byte_token_rate"),
            "v02_byte_token_rate": topo_block["macro"].get("byte_token_rate"),
            "v01": v01_block,
        }

    baselines: dict[str, Any] = {}
    for kind in ("bpe", "unigram"):
        hf_path = args.baselines_dir / f"{kind}.json"
        hf_tok = try_load_hf(hf_path)
        if hf_tok is None:
            continue
        print(f"Evaluating baseline {kind}…")

        def _enc(text: str, _t=hf_tok) -> list[int]:
            return _t.encode(PreTokenizer().normalize(text)).ids

        baselines[kind] = eval_encoder(kind, _enc, args.langs, args.corpus_dir)

    comparison: dict[str, Any] = {}
    if "bpe" in baselines:
        comparison["wf_ratio_vs_bpe"] = (
            topo_block["macro"]["wf"] / baselines["bpe"]["macro"]["wf"]
            if baselines["bpe"]["macro"]["wf"]
            else None
        )
    if "unigram" in baselines:
        comparison["wf_ratio_vs_unigram"] = (
            topo_block["macro"]["wf"] / baselines["unigram"]["macro"]["wf"]
            if baselines["unigram"]["macro"]["wf"]
            else None
        )

    out = {
        "version": "0.2",
        "track": "topo",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "vocab": str(args.vocab),
        "topo": {
            **topo_block,
            "roundtrip": roundtrip,
            "encode_mode": tok.encode_mode,
        },
        "vs_v01": vs_v01,
        "baselines": baselines,
        "comparison": comparison,
        "targets": {
            "macro_wf_max": 3.0,
            "parity_gap_max": 1.5,
            "indic_bpt_min": 3.0,
            "byte_token_rate_max": 0.05,
            "note": "Success criteria from Topo v0.2 plan.",
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Topo v0.2 macro:")
    print(
        f"  WF={topo_block['macro']['wf']:.4f}  BpT={topo_block['macro']['bpt']:.4f}  "
        f"byte_rate={topo_block['macro'].get('byte_token_rate', float('nan')):.4f}"
    )
    pg = topo_block["parity_gap"]
    if pg:
        print("  Parity: " + ", ".join(f"{k}={v:.3f}" for k, v in pg.items()))
    if comparison:
        print(f"  vs BPE WF ratio={comparison.get('wf_ratio_vs_bpe')}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
