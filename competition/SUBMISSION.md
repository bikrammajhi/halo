# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): inkling2-small-tokenization-cpu16
- Best-use tracks: none
- Team lead: @bikrammajhi
- Branch of the public fork that holds the final code: work

## What changed and why

Raw-text preprocessing now batches valid documents through the existing tokenizer API instead of calling it once per document. Empty inputs and documents that encode to no IDs are dropped in that map, removing the separate full-corpus rejection filter. Packed text rows no longer allocate an attention mask that the packer immediately discards. Token IDs, row ordering, truncation, EOS handling, and empty-input rejection stay unchanged.

## Result

- Whole sample: **4,217,964.3 → 6,065,018.8 text-tokens/s**, a **1.4379× speedup (+43.79%)**.
- Conditions: one H200 node, CPU only on 16 pinned CPUs, 100,000 pinned FineWeb-Edu rows, 3 interleaved repeats per side, base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`, measured head `063606ef2d31236efbfd0c0a6a89a669b060b094`.
- Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
```

One H200 on the host; the row itself uses only 16 pinned CPUs. A cold reproduction took 2.2 minutes, including public tokenizer and dataset downloads. Base and head produced the same `batch_digests_sha256`.

## What it builds on

Nothing beyond Halo's existing code and dependencies.

## Limits

Measured on one H200 node with 16 pinned CPUs. Other CPU and GPU types were not measured, and no GPU training-step optimization is claimed. Empty inputs and empty encodings retain the baseline rejection behavior.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bikrammajhi, 2026-12-04
