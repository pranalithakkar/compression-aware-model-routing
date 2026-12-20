# Data and result interfaces

The router is trained offline from the benchmark and measurement files.
This page is the contract. If a field changes, update it here.

## Inputs (what the router reads)

### `data/subsets.jsonl` (benchmark data)
One JSON object per line:

| field | type | notes |
|---|---|---|
| `id` | str | unique, stable across all variants, e.g. `gsm8k-123` |
| `dataset` | str | `gsm8k` \| `mmlu` \| `nq` (used for stratified splits and task shift) |
| `prompt` | str | exact user message sent to the models (default embedding input) |
| `question` | str | raw question without instructions (`--embed_field question` ablation) |

### `cache/<variant>.jsonl` (scored inference cache)
One line per (prompt, variant), bs=1 measurements:

| field | type | required | notes |
|---|---|---|---|
| `id` | str | yes | matches `subsets.jsonl` |
| `dataset` | str | yes | |
| `correct` | bool | yes | scored answer |
| `energy_j` | float | yes* | GPU energy for this query |
| `e2e_s` | float | yes* | end-to-end latency |
| `ttft_s` | float | optional | time to first token |
| `dyn_energy_j` | float | optional | energy minus idle power × time |
| `energy_est_j` | float | optional | avg power of (variant, dataset) × `e2e_s`; same totals as `energy_j`, far less per-prompt noise (recommended per-prompt cost) |
| `dyn_energy_est_j` | float | optional | (avg power − idle power) × `e2e_s` |
| `output_tokens` | int | optional | |
| `peak_mem_mib` | float | optional | |

\* At least the field named by `router.cost_metric` must be present. Variant
names come from the file name (`fp16`, `int4`, `small`, ...). Only prompts
present in **every** requested variant's cache are used.

Each line also carries extra fields, which the router ignores:
- `response_text`, `prompt_tokens`, `finish_reason` (`length` means truncated)
- the scorer's `extracted_answer`, `parse_status` and `extraction_method`

Written by `scripts/build_cache.py` from the raw runs in `cache/raw/`.

### `cache/<variant>.meta.json`
`idle_power_w` is used to turn router latency into an energy estimate. The
same file also records:
- checkpoint, pinned revision, dtype and quantization (from `configs/models.yaml`)
- `weights_gib`
- GPU name, UUID and driver
- vLLM version
- the idle-power procedure, plus every measurement session
- `avg_power_w` per dataset, used for `energy_est_j`
- overall accuracy and the truncation count

### `results/batch_sweep_<variant>.csv` (serving & measurement)
`scripts/sweep_concurrency.py`: one row per concurrency level (`batch_size`)
with these columns:
- `throughput_tok_s`, `requests_per_s`
- `ttft_p50_s`, `ttft_p95_s`, `e2e_p50_s`, `e2e_p95_s`
- `energy_per_query_j`, `energy_per_token_j`, `dyn_energy_per_query_j`

`carouter.labels.cost_order_from_sweep` can read it, but `scripts/train_router.py` does not
call it: the router orders variants by mean cost in the bs=1 cache. The sweep is
used by the load-aware routing analysis (`scripts/load_aware_routing.py`) to scale costs by load.

### `results/memory_<variant>.json` (serving & measurement)
`scripts/profile_memory.py`: peak GPU memory per variant, measured once per variant
(not per prompt, so the cache's optional `peak_mem_mib` field stays empty).
- `as_deployed`: NVML memory used at the serving budget (`gpu_memory_utilization` 0.90)
- `min_util`, `min_budget_gib`, `min_footprint_peak_gib`: smallest budget that still starts
  with `max_model_len` 4096 and serves the heaviest cached request per dataset, and the
  NVML peak while serving at that budget
- `vllm_profile`: vLLM's startup breakdown (weights, activation peak, CUDA graphs, KV pool)
- `kv_analytic`: KV bytes per token and the KV needed by the largest / p99 cached requests

### `results/cache_stats.json` (serving & measurement)
`scripts/analyze_cache.py`: bootstrap CIs, paired accuracy differences, routing headroom and
two oracle routers (unsolvable prompts to the cheapest variant, or to the most expensive).

## Router outputs used by evaluation

`results/<tag>/` from `scripts/train_router.py`:

- **`predictions.csv`**: one row per test prompt: `id, dataset, label` (cheapest
  correct variant), then `p_<router>_<variant>` = predicted P(variant correct).
  This is enough to re-run any routing policy or sweep without retraining.
- **`operating_points.csv`**: for each router × policy (`threshold` τ /
  `utility` λ) × knob value: `accuracy`, `mean_<cost_metric>` (router overhead
  included), `frac_<variant>`. Plug these into the Pareto plots.
- **`summary.json`**: measured cost order, train-split mean costs, classifier
  quality (AUC / Brier / calibration per variant, label accuracy) and router
  overhead (`embed_ms`, `classify_ms`, `total_ms`, `p95_ms`, `energy_j`).
- **`routers.pkl`**: fitted routers.

From `scripts/task_shift.py`: **`task_shift.csv`**, with in-distribution vs
held-out-dataset metrics on identical test prompts.

Fixed baselines (always-X, random, oracle) and the final Pareto figures are
computed by the evaluation component from the same cache.
