#!/usr/bin/env python3
"""Train Topo v0.1 branching-entropy vocabulary on IndicCorp subset."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    class tqdm:  # type: ignore[no-redef]
        """Minimal stub supporting `with tqdm(...) as pbar` and iterables."""

        def __init__(self, iterable=None, **kwargs):
            self._iterable = iterable
            self.n = 0

        def __iter__(self):
            if self._iterable is None:
                return iter(())
            for item in self._iterable:
                self.n += 1
                yield item

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def update(self, n=1):
            self.n += n

        def close(self):
            pass

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from topo_tokenizer import DEFAULT_LANGS, TopologicalVocabBuilder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Topo v0.1 branching-entropy vocab")
    p.add_argument("--corpus-dir", type=Path, default=ROOT / "data" / "corpus")
    p.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "topo" / "v0.1")
    p.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    p.add_argument("--target-vocab-size", type=int, default=10_000)
    p.add_argument("--max-subword-len", type=int, default=12)
    p.add_argument("--min-score", type=float, default=0.1)
    p.add_argument("--length-power", type=float, default=1.2)
    p.add_argument(
        "--max-lines-per-lang",
        type=int,
        default=0,
        help="If >0, cap lines per language (debug)",
    )
    return p.parse_args()


def iter_train_lines(corpus_dir: Path, langs: list[str], max_lines_per_lang: int):
    """Round-robin lines across languages for balanced trie updates."""
    handles = []
    for lang in langs:
        path = corpus_dir / f"{lang}.train.txt"
        if not path.exists():
            raise FileNotFoundError(f"Missing train file: {path}")
        handles.append((lang, path.open(encoding="utf-8")))

    counts = {lang: 0 for lang in langs}
    try:
        alive = list(range(len(handles)))
        with tqdm(desc="Streaming train lines", unit="line") as pbar:
            while alive:
                next_alive = []
                for idx in alive:
                    lang, fh = handles[idx]
                    if max_lines_per_lang and counts[lang] >= max_lines_per_lang:
                        continue
                    line = fh.readline()
                    if not line:
                        continue
                    counts[lang] += 1
                    next_alive.append(idx)
                    pbar.update(1)
                    yield line
                alive = next_alive
    finally:
        for _, fh in handles:
            fh.close()


def main() -> int:
    args = parse_args()
    if not args.corpus_dir.is_dir():
        print(f"Missing corpus dir: {args.corpus_dir}", file=sys.stderr)
        return 1

    print(f"Corpus: {args.corpus_dir}")
    print(f"Languages: {', '.join(args.langs)}")
    print(
        f"Params: target_vocab_size={args.target_vocab_size} "
        f"max_subword_len={args.max_subword_len} min_score={args.min_score} "
        f"length_power={args.length_power}"
    )

    builder = TopologicalVocabBuilder(
        target_vocab_size=args.target_vocab_size,
        max_subword_len=args.max_subword_len,
        min_score=args.min_score,
        length_power=args.length_power,
    )
    builder.fit(
        iter_train_lines(args.corpus_dir, args.langs, args.max_lines_per_lang),
        show_progress=False,  # outer tqdm already covers streaming
        progress_desc="Building trie",
    )

    # Second progress for DFS is internal and silent; scoring is after stream.
    print("Scoring candidates and building vocab…")
    # fit already scored; just report
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = args.out_dir / "vocab.json"
    builder.save(vocab_path)

    report = {
        "version": "0.1",
        "track": "topo",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "languages": args.langs,
        "target_vocab_size": args.target_vocab_size,
        "max_subword_len": args.max_subword_len,
        "min_score": args.min_score,
        "length_power": args.length_power,
        "vocab_size": len(builder.vocab),
        "structural_size": builder.structural_size,
        "candidates_scored": len(builder.candidate_scores),
        "top_candidates": builder.top_candidates(50),
        "vocab_path": str(vocab_path),
    }
    report_path = args.out_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"  vocab_size={len(builder.vocab):,} structural={builder.structural_size:,}")
    print(f"  Wrote {vocab_path}")
    print(f"  Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
