# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-par-ep1
- Best-use tracks: none
- Team lead: @bikrammajhi
- Branch of the public fork that holds the final code: opt-gpt-oss-sft-par-ep1

## What changed and why

Added an opt-in full-SFT pure-EP throughput mode in `scripts/training/sft.py` and `halo/trainers/sft_rules.py`. It enables Liger fused linear cross-entropy, disables gradient checkpointing through 16,384 tokens per micro-batch, and checkpoints every second decoder layer above that budget and below 32,768 tokens. At 32,768 tokens and above, EP1 enables FSDP re-sharding after forward, eliminating checkpointing at exactly 32,768 and retaining every-second-layer checkpointing above it; unsupported EP>1 layouts retain their checkpointing fallback. Both Transformers checkpointing argument mirrors are updated together, preserving the scoped EP checkpoint path and existing Liger choices. The policy targets gathered-parameter memory, recompute, and logits-memory overhead without changing the rows, token IDs, optimizer, model, or training hyperparameters.

## Result

On 8× B200, the geometric mean across all 12 required points improved from **16,538.0 to 19,042.6 tokens/s/GPU**, a **1.1514× (+15.14%)** gain. The reference run used seed 42, 25 steps, three interleaved repeats per side, and one discarded warm-up per side. Every point was outside noise; `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` passed on every repeat.

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---:|---:|
| seq 1k, batch 1 | 4,283.8 | 4,845.2 |
| seq 1k, largest batch that fits (32) | 25,553.4 | 30,295.8 |
| seq 2k, batch 1 | 8,223.7 | 9,137.2 |
| seq 2k, largest batch that fits (32) | 25,570.4 | 28,109.4 |
| seq 4k, batch 1 | 12,925.4 | 15,025.3 |
| seq 4k, largest batch that fits (16) | 25,049.0 | 27,530.8 |
| seq 8k, batch 1 | 17,382.3 | 20,851.9 |
| seq 8k, largest batch that fits (8) | 23,675.1 | 26,195.6 |
| seq 16k, batch 1 | 19,607.8 | 24,589.1 |
| seq 16k, largest batch that fits (4) | 21,412.6 | 23,995.7 |
| seq 32k, batch 1 | 18,099.5 | 21,904.8 |
| seq 32k, largest batch that fits (2) | 17,960.0 | 20,650.0 |

## How to reproduce

```bash
HALO_SFT_EP_THROUGHPUT=1 python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-par-ep1 --point 32768x1 --root /mnt/scratch
```

Run this command from both the base commit and this branch on 8× B200. Cold-cache runs, including model download and data construction, passed in **1,517 seconds on base** and **994 seconds on head**. The manifest records the slower run as **25.3 minutes**. Their `REFERENCE_RESULT` batch digests match (`a8ae8cc7bf65ab43b42f23b593e22ba298a04712f15df40b2f2ebdbd4f37ba30`). Both logs are included under `competition/artifacts/gpt-oss-sft-par-ep1/`.

## What it builds on

Nothing.

## Limits

Full-SFT pure EP only. Small micro-batches trade higher activation memory for less recompute; other layouts and GPU types are untested. EP>1 does not use FULL_SHARD and retains its checkpointing fallback.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bikrammajhi, 2026-12-04
