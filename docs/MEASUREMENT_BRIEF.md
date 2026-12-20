# Model serving and measurement

Historical measurement protocol and results; see `ACKNOWLEDGMENTS.md` for contributors.
Status: **final.** The full cache is built and validated (`build_cache.py`: `validation passed`).

See `docs/INTERFACES.md` for the field contract and `docs/HANDOFF_CACHE.md` for protocol and caveats. The results below refer to the original frozen cache.

## 1. What was done, in one paragraph

Every one of the 15,000 prompts in `data/subsets.jsonl` (5,000 each of GSM8K, MMLU, NQ) was run
on three variants of Qwen2.5 with vLLM 0.35.0 on an exclusive A100-40GB node, one request at a
time, with greedy decoding. Each request's latency, token counts, GPU energy (NVML counter read
before and after) and full response text were stored, then scored offline. 45,000 requests,
0 failures, 7.8 A100-hours. A separate concurrency sweep (1/8/32/64 concurrent requests) measures
how the costs change under load.

## 2. The three variants (`configs/models.yaml`)

| Name | Checkpoint | Weights | Min. GPU memory (measured) |
|---|---|---|---|
| `fp16` | Qwen2.5-7B-Instruct, float16 | 14.19 GiB | 16.7 GiB |
| `int4` | Qwen2.5-7B-Instruct-AWQ (4-bit weights, group 128, Marlin kernels) | 5.19 GiB | 7.6 GiB |
| `small` | Qwen2.5-1.5B-Instruct, float16 | 2.88 GiB | 5.1 GiB |

Min. GPU memory is the NVML peak at the smallest vLLM budget that still serves a 4,096-token
context and the heaviest cached request per dataset (`scripts/profile_memory.py`, binary search,
±0.5 GiB). At the default budget (0.90) every variant uses 36.1 GiB, because vLLM pre-allocates.
int4 needs 2.2× less than fp16 (weights alone: 2.7×); every server has ~2.3 GiB of fixed
overhead. All three fit on one 40 GB A100 (29.4 GiB). KV cache: 56 KiB/token (7B), 28 KiB/token
(1.5B).

## 3. Results (batch size 1, 5,000 prompts per dataset)

| Variant | GSM8K acc | MMLU acc | NQ acc | GSM8K J/q | MMLU J/q | NQ J/q | GSM8K s/q |
|---|---|---|---|---|---|---|---|
| fp16 | 0.946 | 0.699 | 0.165 | 821 | 26.8 | 40.2 | 2.73 |
| int4 | 0.940 | 0.690 | 0.145 | 361 | 13.3 | 19.2 | 1.32 |
| small | 0.777 | 0.582 | 0.095 | 205 | 7.0 | 11.6 | 1.04 |

- Cost order is **small < int4 < fp16** on every dataset. 95% CIs: accuracy ±0.6–1.4 points, energy ±1–4%.
- int4 costs 2.0–2.3× less energy than fp16 and loses 0.6–2.1 accuracy points (small but significant in paired bootstrap).
- small costs 3.5–4.0× less and loses 7–17 points.
- Why: at batch size 1, generating each token reads all the weights from GPU memory, so smaller
  weights mean less time per token. Board power varies much less (301 / 274 / 196 W), so
  energy savings mostly come from time savings.

Routing headroom (cost order small → int4 → fp16, using `energy_est_j`):

| | GSM8K | MMLU | NQ | All |
|---|---|---|---|---|
| solved by small | 77.7% | 58.2% | 9.5% | 48.5% |
| first solved by int4 | 18.0% | 18.4% | 8.4% | 15.0% |
| only fp16 solves | 1.4% | 2.5% | 3.3% | 2.4% |
| no variant solves | 2.9% | 20.8% | 78.8% | 34.2% |

Oracle (cheapest correct variant): accuracy 0.658 vs always-fp16 0.603 at 296 J/query. Two costs,
differing only on the 34.2% no variant solves:

| Oracle | Unsolvable prompts go to | J/query | vs always-fp16 |
|---|---|---|---|
| optimistic | small | 89.0 | 3.3× less |
| matches `none_policy: most_expensive` | fp16 | 106.6 | 2.8× less |

Compare a learned router trained with `most_expensive` against the 106.6 J oracle. All numbers:
`python scripts/analyze_cache.py` (writes `results/cache_stats.json`).

Concurrency sweep (768 requests per level), energy per query relative to fp16:

| Concurrent requests | 1 | 8 | 32 | 64 |
|---|---|---|---|---|
| int4 / fp16 | 0.44 | 0.50 | 0.71 | 0.84 |
| small / fp16 | 0.29 | 0.29 | 0.31 | 0.33 |

int4's saving shrinks under load (batching spreads the weight reads); small's does not.
Figure: `figures/sweep_energy_throughput.pdf`. Data: `results/batch_sweep_{fp16,int4,small}.csv`.

## 4. Required cache files

The original cache is distributed separately. The zip has no top folder, so unzip it into `cache/`
from the repo root: `unzip cache.zip -d cache`. The sweep CSVs are committed in the repo.

```
cache/
  fp16.jsonl  int4.jsonl  small.jsonl      one row per prompt: id, dataset, correct, energy_j,
                                           energy_est_j, e2e_s, ttft_s, output_tokens,
                                           response_text, finish_reason, extraction_method, ...
  fp16.meta.json ...                       checkpoint, GPU, vLLM version, idle power, avg power
  raw/                                     unscored per-request logs (input for re-scoring)
results/batch_sweep_*.csv                  concurrency sweep (in git, not in the zip)
```

All three cache files contain exactly the same 15,000 ids as `data/subsets.jsonl`.

## 5. How to use it

**Which cost column:** use `energy_est_j` for per-prompt cost. The NVML counter updates in coarse
steps (~28 J), so a 50–150 ms MMLU/NQ request often reads 0 J (25% of readings in a 600-request
audit). `energy_est_j` = the variant's measured average power on that dataset × the request's
measured time. It keeps every total and mean identical to `energy_j` and removes the counter
noise. `energy_j` (raw) is still in the file.

**Train the router on all three variants** (the script defaults to two):

```bash
python scripts/train_router.py --variants fp16 int4 small --cost-metric energy_est_j
```

**Re-score without a GPU** (after any change to `carouter/scoring.py`):

```bash
python scripts/build_cache.py --variants fp16 int4 small
```

It reads `cache/raw/`, re-scores from the stored text and must print `validation passed`.

## 6. Measurement-related scoring and cost handling

| File | Component | Change | Why |
|---|---|---|---|
| `carouter/scoring.py` (+ `tests/test_scoring.py`) | Data & scoring | GSM8K fallback: if strict parsing fails, accept a final-answer line with exactly one number (ignoring numbers restated from the question), then a `\boxed{}` value only if every box in the response agrees. `extraction_method` records `final_marker_sentence` or `single_boxed`. | The 1.5B model writes "Final answer: Tom has 38 photos."; strict parsing scored 71/100 pilot answers wrong. Pilot GSM8K accuracy for small went 0.27 → 0.79; no answer flipped from correct to wrong in any variant. |
| `carouter/labels.py` | Router | Added `energy_est_j`, `dyn_energy_est_j` to `METRICS` | So `--cost-metric energy_est_j` loads the column. No router logic changed. |
| `configs/router.yaml` | Router | Comment lists `energy_est_j` as a cost option | Documentation only. `cost_metric` is still `energy_j` by default. |


## 7. Limitations and follow-up considerations

- **NQ:** even fp16 gets only 16.5% under exact match, so 78.8% of NQ prompts have no correct
  variant. With `none_policy: most_expensive` they are labelled fp16, which teaches the router to
  pay for fp16 with no accuracy gain. Consider `none_policy: cheapest`, or report NQ separately.
- **Workload, not benchmark:** 4,256 GSM8K and 4,802 NQ prompts come from training splits. Call
  the 15,000 prompts a fixed routing workload, not benchmark accuracy.
- **Truncation:** 0.5–2.8% of MMLU answers hit the 32-token limit (`finish_reason == "length"`);
  they are scored as-is. Unparsed answers: fp16 147, int4 27, small 466.
- The router is trained on batch-size-1 costs. The sweep feeds the load-aware routing analysis
  (`scripts/load_aware_routing.py`), not `train_router.py`.

## 8. Measurement implementation

| Path | Purpose |
|---|---|
| `configs/models.yaml` | variant pool, pinned revisions |
| `carouter/serving.py`, `scripts/vllm_args.py` | vLLM server launch and streaming client with NVML energy |
| `scripts/run_cache.py` | resumable bs=1 run over all prompts, writes `cache/raw/` |
| `scripts/build_cache.py` | scores, validates, adds `energy_est_j`, writes `cache/` |
| `scripts/sweep_concurrency.py`, `scripts/plot_sweep.py` | concurrency sweep and its figure |
| `scripts/report_pilot.py` | per-variant summary and energy-audit statistics |
| `slurm/run_variant.sbatch` | NYU HPC job (Singularity + overlay) |
| `tests/test_measurement.py` | tests for the above |
| `report/systems_section.tex`, `report/slides_systems.md` | historical collaborative report and slide notes |
