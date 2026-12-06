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
- Branch of the public fork that holds the final code: opt-gpt-oss-sft-par-ep8

## What changed and why

Added an opt-in full-SFT pure-EP throughput mode in `scripts/training/sft.py` and `halo/trainers/sft_rules.py`. It enables Liger fused linear cross-entropy, disables gradient checkpointing through 16,384 tokens per micro-batch, and checkpoints every second decoder layer above that budget and every layer above 32,768 tokens. Both Transformers checkpointing argument mirrors are updated together, preserving the scoped EP checkpoint path and existing Liger choices. The policy targets recompute and logits-memory overhead without changing the rows, token IDs, optimizer, model, or training hyperparameters.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
HALO_SFT_EP_THROUGHPUT=1 python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-par-ep1 --point 32768x1 --root /mnt/scratch
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

Nothing.

## Limits

Full-SFT pure EP only. Small micro-batches trade higher activation memory for less recompute; other layouts and GPU types are untested. The official full sweep is pending, so no result is claimed yet.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bikrammajhi, 2026-12-04
