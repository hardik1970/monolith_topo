# monolith_topo

**Topo** — topological / branching-entropy tokenizer for multilingual Indic text.

Learns a vocabulary from branching entropy (and hybrid length scores), then segments with min-token DP — parallel ablation to TokenGraph.

## Package

`src/topo_tokenizer/` — `TopologicalTokenizer`, `TopologicalVocabBuilder`, trie, pretokenizer, metrics.

## Install

```bash
pip install -e ".[dev]"
```

## Train

```bash
python scripts/train_topo.py
```

Hyperparameters live in `configs/train.yaml`. Research notes: `docs/research.md`.

## License

MIT