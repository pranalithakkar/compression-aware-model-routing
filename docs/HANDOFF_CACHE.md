# Original measurement cache

Status: **final. Full cache built and validated** (15,000 prompts × 3 variants, `build_cache.py`:
`validation passed`, 0 failed requests). Compute: 7.8 A100-hours (fp16 4.1 h, int4 2.0 h, small 1.6 h).

## Expected cache layout

```
cache/
  fp16.jsonl   fp16.meta.json     Qwen2.5-7B-Instruct, float16
  int4.jsonl   int4.meta.json     Qwen2.5-7B-Instruct-AWQ (w4, g128, awq_marlin)
  small.jsonl  small.meta.json    Qwen2.5-1.5B-Instruct, float16
  raw/                            unscored per-request logs, sessions, errors (keep, don't edit)
results/
  batch_sweep_{fp16,int4,small}.csv   concurrency 1/8/32/64, 768 requests per level
```

Field-level contract: `docs/INTERFACES.md`. Every `cache/<v>.jsonl` has exactly the same
15,000 ids as `data/subsets.jsonl` — `build_cache.py` refuses to write otherwise.

## How the numbers were produced

| Item | Setting |
|---|---|
| GPU | 1 × NVIDIA A100-SXM4-40GB per job, exclusive node (NYU cloud bursting) |
| Server | vLLM 0.35.0, OpenAI chat API, streaming, one request at a time (bs=1) |
| Checkpoints | pinned revisions in `configs/models.yaml` |
| Decoding | greedy (temperature 0, top_p 1, repetition_penalty 1.0, seed 0); Qwen's default generation config disabled (`--generation-config vllm`) |
| Prompt | `prompt` field as the single user message, Qwen chat template |
| Max new tokens | per row (`max_new_tokens`: GSM8K 1024, MMLU 32, NQ 64) |
| Energy | NVML total-energy counter read before/after each request → `energy_j` |
| Idle power | 30 s NVML window after load + 20 warm-up requests → `idle_power_w` in meta |
| `dyn_energy_j` | `energy_j − idle_power_w × e2e_s`, **not clamped** (can be slightly negative for very short requests) |
| Failures | retried 3×; never scored as wrong; any unresolved error blocks validation |

## Things to know before using it

1. **Which cost to use: `energy_est_j` for anything per prompt.** The NVML energy counter ticks in
   coarse steps, so a 50–150 ms MMLU/NQ request reads either 0 J or a whole step (~28 J).
   The fp16 MMLU repeat audit (200 prompts × 3) found 151/600 readings at 0 J and a per-prompt
   CV of 0.87 for `energy_j` vs 0.027 for latency. Means are still sound (23.5 ± 0.8 J).
   `energy_est_j` = (variant, dataset) average power × `e2e_s`. It is not a per-request measurement:
   it apportions the measured aggregate energy by each request's measured time. Identical totals
   and means, no counter noise. Use it with `--cost-metric energy_est_j`. `energy_j` is kept raw. Means of either give the same cost order;
   `dyn_energy_est_j` is the idle-subtracted version.
2. **Truncation.** `finish_reason == "length"` means the answer hit `max_new_tokens`. 0.5–2.8 % of MMLU
   (the model starts reasoning on math questions), ≤0.3 % elsewhere. Total truncated: fp16 148, int4 29, small 138. They are scored as-is.
3. **Re-scoring is free.** `response_text` is stored, so a scorer change only needs
   `python scripts/build_cache.py --variants fp16 int4 small` — no GPU.
4. **GSM8K scorer fallback** (commit `cd25ac7`): the 1.5B model often writes
   `Final answer: Tom has 38 photos.`. After strict parsing fails, the scorer now accepts a final-answer
   line with exactly one number (ignoring numbers restated from the question), then a `\boxed{}` value if it is the only one in the response.
   `extraction_method` records which rule fired (`final_marker_sentence`, `single_boxed`).
5. **NQ is mostly unsolved.** Strict exact match gives 16.5 % (fp16), 14.5 % (int4), 9.5 % (small). In a
   100-prompt sample most misses were genuinely wrong answers, not formatting. The unsolvable-prompt label policy affects routing; see the scoring and router documentation.
6. **Training-split overlap.** 4,256 GSM8K and 4,802 NQ prompts come from the datasets' *train* splits.
   Describe the set as a fixed routing workload, not as benchmark accuracy.

## Full-run numbers (5,000 prompts per dataset, bs=1)

| Variant | GSM8K acc | MMLU acc | NQ acc | GSM8K J/q | MMLU J/q | NQ J/q | GSM8K s/q |
|---|---|---|---|---|---|---|---|
| fp16 | 0.946 | 0.699 | 0.165 | 821 | 26.8 | 40.2 | 2.73 |
| int4 | 0.940 | 0.690 | 0.145 | 361 | 13.3 | 19.2 | 1.32 |
| small | 0.777* | 0.582 | 0.095 | 205 | 7.0 | 11.6 | 1.04 |

Overall accuracy: fp16 0.603, int4 0.592, small 0.485. Unparsed responses: fp16 147, int4 27, small 466.

\* With the GSM8K fallback (cd25ac7, d556244). In the pilot, strict parsing alone gave 0.27: 71 of 100 small answers were sentence-style and unparsed. The fallback changed no correct answer to wrong in any variant.

Measured cost order (cheapest first): **small < int4 < fp16** on every dataset.

## Reproduce

```bash
# on HPC, from the repo root, with SIF/OVERLAY/HF_HOME exported
sbatch -J cache-fp16 slurm/run_variant.sbatch fp16 cache          # resumable
sbatch -J sweep-int4 slurm/run_variant.sbatch int4 sweep --n-per-dataset 256
singularity exec --overlay $OVERLAY:ro $SIF bash -c "source /ext3/env.sh; \
  python scripts/build_cache.py --variants fp16 int4 small"
sbatch -J mem-fp16 slurm/profile_memory.sbatch fp16                  # peak memory, ~30 min
python scripts/analyze_cache.py                                      # CIs, oracles (no GPU)
```
