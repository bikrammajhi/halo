# Validation evidence

## Official result

- Row: `gpt-oss-20b-sft-par-ep1`
- Base: `d19049546d6c36f541cb8237f1a0149d60508dbd`
- Official measured head: `e4dc65581ee12c00ae5acdef4522716298fde643` plus the exact subsequently committed throughput-policy diff
- Hardware: 8× NVIDIA B200
- Repeats: 3 interleaved repeats per side, seed 42, 25 steps
- Result: 16,538.0 → 19,042.6 tokens/s/GPU; geometric-mean gain 1.1514441935722934
- Coverage: 12 of 12 required points; all 12 outside noise
- Verdict: pass; no failed checks
- `compare.py report`: produced a result block with no problems; the manifest block was copied without editing its values

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Checks |
|---|---:|---:|---:|---|
| seq 1k, batch 1 | 4,283.8 | 4,845.2 | 1.131× | all passed |
| seq 1k, largest batch that fits (32) | 25,553.4 | 30,295.8 | 1.186× | all passed |
| seq 2k, batch 1 | 8,223.7 | 9,137.2 | 1.111× | all passed |
| seq 2k, largest batch that fits (32) | 25,570.4 | 28,109.4 | 1.099× | all passed |
| seq 4k, batch 1 | 12,925.4 | 15,025.3 | 1.162× | all passed |
| seq 4k, largest batch that fits (16) | 25,049.0 | 27,530.8 | 1.099× | all passed |
| seq 8k, batch 1 | 17,382.3 | 20,851.9 | 1.200× | all passed |
| seq 8k, largest batch that fits (8) | 23,675.1 | 26,195.6 | 1.106× | all passed |
| seq 16k, batch 1 | 19,607.8 | 24,589.1 | 1.254× | all passed |
| seq 16k, largest batch that fits (4) | 21,412.6 | 23,995.7 | 1.121× | all passed |
| seq 32k, batch 1 | 18,099.5 | 21,904.8 | 1.210× | all passed |
| seq 32k, largest batch that fits (2) | 17,960.0 | 20,650.0 | 1.150× | all passed |

## Clean-checkout reproduction

- Head: passed at 22,410.525592808608 tokens/s/GPU, 137.4205470085144 GiB peak allocated memory, 994 seconds from an empty scratch root and Hugging Face cache.
- Base: passed at 18,171.239508050065 tokens/s/GPU, 98.15806531906128 GiB peak allocated memory, 1,517 seconds from an empty scratch root and Hugging Face cache, after config parsing and an 8-GPU compute preflight.
- Both `REFERENCE_RESULT` records have batch digest `a8ae8cc7bf65ab43b42f23b593e22ba298a04712f15df40b2f2ebdbd4f37ba30`, identical canonical data SHA-256, and identical reference-kit hashes. Neither log contains a traceback.
- `run.minutes: 25.3` is the slower 1,517-second base run divided by 60 and rounded up to one decimal. Both clean runs fit within the 30-minute budget.
- The successful base function call was `fc-01M9B1DQXM69RF7E7MTBK6MQF8`. Earlier incomplete client-side attempts produced no result and were not used.

## Local validation

- Ruff: all checks passed; all three touched Python files already formatted.
- Focused CPU tests: 35 passed in `tests/cpu/trainers/test_sft_rules.py`.
- Manifest: exact template keys and value types; `extra` contains only quoted strings; all 12 points and three repeats match the generated `compare.py report` block exactly.
- Reference kit: no differences from the base commit in `scripts/benchmarks/reference`, its package initializers, or `tests/common`.
- Repository: private visibility confirmed; one collaborator (`bikrammajhi`); nine remote branches; no added symlinks, submodules, files over 10 MB, or credential patterns in branch history/current changes.
- Write-up: required team-lead, method, results, reproduction, third-party-materials, limitations, and Platforms used sections present; static HTML parsed successfully. The Space `iiserkbikram/halo-gpt-oss-ep-throughput` exists and is private.
- Conventions: with the documented port-range fix, 759 tests and 4,177 subtests passed; four tests skipped. Seven unrelated failures remain: the known borderline `test_ep_grad_scoring.py` numerical assertion, five `test_gloo_harness.py` OMP/thread expectations outside the touched code, and one Modal-specific `/proc/self/clear_refs` host-memory assertion. No test or check was edited to hide these failures.
- Upstream rules: the current cutoff is Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC). The upstream notes explicitly keep this base's measurements valid without merging.
