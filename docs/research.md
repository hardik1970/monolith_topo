# Topo (branching-entropy tokenizer)

Side ablation. Specs: `Topo/`. Source notes: `Slight Change in Implementation.txt`.

## Idea

Score candidate spans with **branching entropy × length** (and later hybrid + DP), without a full TokenGraph composition stack.

## Versions

| Version | Approach | Result |
|---------|----------|--------|
| v0.1 | Byte-collapsed entropy vocab | Word fertility ~17 (unusable) |
| v0.2 | Alphabet + hybrid score + DP | Macro WF ~6.04 (~2.57× BPE) |

## Why frozen

Not competitive with BPE/Unigram on fertility. Kept as a negative result: entropy features alone at encode-time did not close the gap.

## Artifacts

- `artifacts/topo/v0.1/`, `artifacts/topo/v0.2/`

## Status

**Frozen ablation.** Documented for completeness; do not extend without a new plan.
