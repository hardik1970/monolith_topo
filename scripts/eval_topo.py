#!/usr/bin/env python3
"""Evaluate Topo v0.1: WF, BpT, Parity Gap (+ optional HF baselines)."""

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

    def tqdm(iterable=None, **kwargs):  # type: ignore[misc]
        return iterable if iterable is not None else range(0)

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from topo_tokenizer import DEFAULT_LANGS, TopologicalTokenizer, evaluate_lines, parity_gaps, summarize_metrics
from topo_tokenizer.pretokenizer import PreTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Eval Topo v0.1 tokenizer")
    p.add_argument("--vocab", type=Path, default=ROOT / "artifacts" / "topo" / "v0.1" / "vocab.json")
    p.add_argument("--corpus-dir", type=Path, default=ROOT / "data" / "corpus")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "topo" / "v0.1" / "metrics.json")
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


def eval_tokenizer(name: str, encode_fn, langs: list[str], corpus_dir: Path) -> dict[str, Any]:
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


class _EncodeAdapter:
    def __init__(self, fn) -> None:
        self._fn = fn

    def encode(self, text: str) -> list[int]:
        return self._fn(text)


def roundtrip_check(tok: TopologicalTokenizer, lines: list[str], sample: int) -> dict[str, Any]:
    pretok = PreTokenizer()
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
        print("Run: python -u scripts/train_topo.py", file=sys.stderr)
        return 1

    print("Evaluating Topo vocab…")
    tok = TopologicalTokenizer.load(args.vocab)
    topo_block = eval_tokenizer("topo", tok.encode, args.langs, args.corpus_dir)

    roundtrip: dict[str, Any] = {}
    for lang in args.langs:
        path = args.corpus_dir / f"{lang}.valid.txt"
        if not path.exists():
            continue
        lines = load_valid_lines(path)
        roundtrip[lang] = roundtrip_check(tok, lines, args.roundtrip_sample)

    baselines: dict[str, Any] = {}
    for kind in ("bpe", "unigram"):
        hf_path = args.baselines_dir / f"{kind}.json"
        hf_tok = try_load_hf(hf_path)
        if hf_tok is None:
            continue
        print(f"Evaluating baseline {kind}…")

        def _enc(text: str, _t=hf_tok) -> list[int]:
            return _t.encode(PreTokenizer().normalize(text)).ids

        baselines[kind] = eval_tokenizer(kind, _enc, args.langs, args.corpus_dir)

    out = {
        "version": "0.1",
        "track": "topo",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "vocab": str(args.vocab),
        "topo": {
            **topo_block,
            "roundtrip": roundtrip,
        },
        "baselines": baselines,
        "targets": {
            "wf_high_resource": 1.5,
            "wf_low_resource": 2.0,
            "parity_gap_max": 1.5,
            "note": "Targets from Slight Change in Implementation.txt; not hard CI fails.",
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pg = topo_block["parity_gap"]
    print("Topo macro:")
    print(f"  WF={topo_block['macro']['wf']:.4f}  BpT={topo_block['macro']['bpt']:.4f}")
    if "en" in pg:
        print(f"  Parity gaps: " + ", ".join(f"{k}={v:.3f}" for k, v in pg.items()))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
