# Memory-regime checkpointing for faster GPT-OSS SFT

**Team lead: @bikrammajhi**

## Summary

This submission adds an opt-in throughput policy for full-parameter GPT-OSS SFT on pure expert-parallel layouts. It combines Liger fused linear cross-entropy with gradient-checkpointing and FSDP re-sharding policies selected by the number of tokens in each micro-batch.

On the official `gpt-oss-20b-sft-par-ep1` reference row, the geometric-mean throughput across all 12 required points increased from **16,538.0 to 19,042.6 tokens/s/GPU** on **8× NVIDIA B200**, a **1.1514× (+15.14%)** improvement. All 12 points were outside noise, and every correctness check passed on all three repeats per side.

## Motivation

The reference configuration already used Liger kernels and sharded EP1 experts, but its memory policy was not adapted to the micro-batch size:

- Recomputing every decoder layer saves activation memory but spends substantial backward time repeating forward work.
- Materializing the full vocabulary logits creates a large transient allocation, especially at large micro-batches.
- At the 32k-token boundary, retaining gathered EP1 parameters after forward increases memory pressure and forces a more conservative checkpointing choice.

The goal was therefore not a new mathematical kernel or a changed training recipe. It was to spend memory and recompute deliberately at each workload size while preserving the model, optimizer, data order, token IDs, and training hyperparameters.

## Method

Setting `HALO_SFT_EP_THROUGHPUT=1` selects the policy in `halo/trainers/sft_rules.py`, wired into `scripts/training/sft.py`.

### Fused loss

The policy enables Liger fused linear cross-entropy while preserving the recipe's other Liger choices. This avoids the ordinary full-logits materialization in the loss path.

### Memory-regime checkpointing

For EP1, the policy uses `max_length × per_device_train_batch_size` as the micro-batch token count:

| Micro-batch tokens | Gradient checkpointing | FSDP re-shard after forward |
|---|---|---|
| At most 16,384 | Off | Off |
| Above 16,384 and below 32,768 | Every second decoder layer | Off |
| Exactly 32,768 | Off | On (`FULL_SHARD`) |
| Above 32,768 | Every second decoder layer | On (`FULL_SHARD`) |

At exactly 32,768 tokens, FULL_SHARD frees enough gathered-parameter memory to remove recompute completely. Above 32,768, the same memory policy supports every-second-layer checkpointing rather than checkpointing every layer.

The implementation updates both Transformers checkpointing argument mirrors together and preserves the existing scoped EP checkpoint path. EP>1 does not use FULL_SHARD: it checkpoints every second layer at 32,768 and every layer above 32,768. Unsupported layouts fail before model loading instead of silently selecting a different policy.

## Results

Measurements used the unmodified reference row, seed 42, 25 steps, one discarded warm-up launch per side, and three interleaved repeats per side on 8× B200.

| Point | Base tokens/s/GPU | Optimized tokens/s/GPU | Speedup |
|---|---:|---:|---:|
| seq 1k, batch 1 | 4,283.8 | 4,845.2 | 1.131× |
| seq 1k, largest batch that fits (32) | 25,553.4 | 30,295.8 | 1.186× |
| seq 2k, batch 1 | 8,223.7 | 9,137.2 | 1.111× |
| seq 2k, largest batch that fits (32) | 25,570.4 | 28,109.4 | 1.099× |
| seq 4k, batch 1 | 12,925.4 | 15,025.3 | 1.162× |
| seq 4k, largest batch that fits (16) | 25,049.0 | 27,530.8 | 1.099× |
| seq 8k, batch 1 | 17,382.3 | 20,851.9 | 1.200× |
| seq 8k, largest batch that fits (8) | 23,675.1 | 26,195.6 | 1.106× |
| seq 16k, batch 1 | 19,607.8 | 24,589.1 | 1.254× |
| seq 16k, largest batch that fits (4) | 21,412.6 | 23,995.7 | 1.121× |
| seq 32k, batch 1 | 18,099.5 | 21,904.8 | 1.210× |
| seq 32k, largest batch that fits (2) | 17,960.0 | 20,650.0 | 1.150× |

The result block in `competition/submission.yaml` was generated directly by `compare.py report`. Its geometric-mean baseline and optimized values are 16,538.0 and 19,042.6 tokens/s/GPU.

### Correctness and memory

Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`. The printed optimizer-update record matched 435 stepped parameters on base and head at every point.

The optimization deliberately trades memory for less recompute. For example, peak allocated memory at 32k batch 1 was 98.2 GiB on base and 137.4 GiB on the optimized run; at 16k batch 1 it was 77.4 GiB and 116.3 GiB respectively. The full per-point memory and timing records are preserved in the committed `result.json`.

## Reproduction

Use the public Halo image on one 8× B200 node. No token, installation step, or logging service is required. The model and dataset are public, and the reference configuration sets `report_to: none`.

For the manifest's single-point reproduction, run this command separately from clean checkouts of the base commit and the submission branch, each with an empty scratch root:

```bash
HALO_SFT_EP_THROUGHPUT=1 python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-par-ep1 --point 32768x1 --root /mnt/scratch
```

The base commit is `d19049546d6c36f541cb8237f1a0149d60508dbd`; the submission branch is `opt-gpt-oss-sft-par-ep1`. Both runs end with a `REFERENCE_RESULT` record. Their batch-digest hashes must match.

Clean-checkout reproduction, including empty Hugging Face caches and model download, completed in **1,517 seconds on base** and **994 seconds on head**. The manifest records the slower base run, rounded up, as **25.3 minutes**. The cold launches reached 18,171.2 and 22,410.5 tokens/s/GPU respectively, and their batch-digest hashes matched exactly: `a8ae8cc7bf65ab43b42f23b593e22ba298a04712f15df40b2f2ebdbd4f37ba30`.

Logs are included at:

- `competition/artifacts/gpt-oss-sft-par-ep1/reproduce-base.log`
- `competition/artifacts/gpt-oss-sft-par-ep1/reproduce-head.log`

To reproduce the complete official comparison instead:

```bash
HALO_SFT_EP_THROUGHPUT=1 python scripts/benchmarks/reference/compare.py run gpt-oss-20b-sft-par-ep1 --base d19049546d6c36f541cb8237f1a0149d60508dbd --repeats 3 --root /mnt/scratch
```

The full sweep covers 12 points with three measured launches per side per point, plus warm-ups and largest-batch probes. The committed `competition/artifacts/gpt-oss-sft-par-ep1/result.json` is the unmodified result of that sweep.

## Third-party materials

- Halo competition base: `d19049546d6c36f541cb8237f1a0149d60508dbd`.
- Model: `unsloth/gpt-oss-20b-BF16`, revision `cc89b3e7fd423253264883a80a4fa5abc619649f`.
- Dataset: `HuggingFaceH4/ultrachat_200k`, `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`; canonical batches were generated by the unmodified reference kit.
- Runtime: White Circle Halo Blackwell 1.3.0 image, NGC PyTorch 26.03, PyTorch 2.11.0+cu130, Transformers 5.24.1, and Liger Kernel 0.8.4.
- No published optimization implementation from another team was reused.

## Platforms used

- **Modal:** one 8× B200 node for profiling, official base/head measurements, and clean-checkout reproduction. Modal was used as compute infrastructure; this submission does not claim a separate partner-track deliverable.
- **OpenCode:** code exploration, implementation, testing, measurement orchestration, and documentation.

## Limitations

The measured policy covers full-SFT pure EP only, and the submitted row targets EP1 on 8× B200. Smaller micro-batches intentionally use more activation memory. Other layouts and GPU types were not measured. EP>1 retains a conservative checkpointing fallback and does not enable FULL_SHARD. No long-context 64k or 128k claim is made.
