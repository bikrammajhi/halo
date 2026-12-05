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

Raw-text preprocessing now batches valid documents and, under `HALO_GIGATOKEN_NATIVE=1`, uses gigatoken's native ragged encoder with direct Arrow-table output instead of materializing Python token lists. Each worker verifies IDs against the HF tokenizer and uses `parallel=False`, preserving the 16-CPU budget. Empty inputs and empty encodings are dropped in the same map, and packed rows do not allocate an attention mask that the packer discards. Token IDs, row ordering, truncation, EOS handling, and empty-input rejection stay unchanged.

## Result

- Whole sample: **3,796,348.1 → 10,930,574.9 text-tokens/s**, a **2.8792× speedup (+187.92%)**.
- Conditions: one H200 node, CPU only on 16 pinned CPUs, 100,000 pinned FineWeb-Edu rows, 5 interleaved repeats per side, base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`, measured head `9d94c5f757b30388726a3f4f6e9cb2cd6883fff0`.
- Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`.

## How to reproduce

```bash
HALO_GIGATOKEN_NATIVE=1 python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
```

One H200 on the host; the row itself uses only 16 pinned CPUs. A cold reproduction took 1.8 minutes, including public tokenizer and dataset downloads. Base and head produced the same `batch_digests_sha256`.

## What it builds on

- gigatoken 0.9.0 (MIT): https://github.com/marcelroed/gigatoken
- Basetenkenizer long-context tokenization article: https://x.com/feilsystem/status/2081868755731394761

## Limits

Measured on one H200 node with 16 pinned CPUs. Other CPU and GPU types were not measured, and no GPU training-step optimization is claimed. The native path requires gigatoken and a supported tokenizer; unsupported tokenizers fail loudly. Empty inputs and empty encodings retain the baseline rejection behavior.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bikrammajhi, 2026-12-04
