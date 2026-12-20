# Compression-Aware Model Routing

Select the lowest-energy sufficient Qwen2.5 model for each prompt, and study the
accuracy, latency, memory and energy trade-offs of dynamic routing.

**Provenance:** This is a standalone working copy of the original collaborative
NYU Efficient AI Computing project. It contains the original team experiments and
saved results, not a claim that one individual performed all of those experiments.
See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for the original source and contributions.
Any new investigations should be documented separately from the reused results.

## Research question

Can a lightweight router identify the least expensive model variant likely to
answer a prompt correctly, and under what serving conditions does routing save
GPU energy?

## Experimental setup

| Model | Identifier | Precision |
| --- | --- | --- |
| Qwen2.5-1.5B-Instruct | `small` | FP16 |
| Qwen2.5-7B-Instruct-AWQ | `int4` | INT4 weights, FP16 activations |
| Qwen2.5-7B-Instruct | `fp16` | FP16 |

- 15,000 unique prompts: 5,000 each GSM8K, MMLU and NQ-Open.
- Zero-shot prompts; numerical, answer-letter, and normalized exact-match scoring.
- Maximum new tokens: 1,024 / 32 / 64, respectively.
- Router split: 8,400 fit, 2,100 validation, 4,500 held-out test (seed 0).
- Original model outputs: 45,000 requests on NVIDIA A100-SXM4-40GB, vLLM 0.35.0.
- Per-query cost: `energy_est_j` in joules, estimated by apportioning measured
  aggregate GPU energy using latency. The raw `energy_j` values are retained.
- Main learner: MiniLM embeddings and per-model logistic regression. Other
  learners, threshold/utility policies and load-aware investigations are included.

The validation set determines operating points. The final router is refitted on
all 10,500 non-test prompts, then evaluated on the 4,500 offline test prompts.
Original benchmark training splits are present; these numbers characterize a
fixed routing workload, not uncontaminated official benchmark scores.

## Saved original results

The following values are for the 4,500 held-out prompts, using frozen outputs.

| Policy | Accuracy | Estimated energy (J/query) |
| --- | ---: | ---: |
| Always FP16 | 59.47% | 294.40 |
| Always INT4 | 58.64% | 130.74 |
| Always 1.5B | 48.04% | 74.21 |
| MiniLM correctness threshold, 0-point validation tolerance | 59.56% | 212.32 |
| MiniLM correctness threshold, 1-point validation tolerance | 58.58% | 144.72 |
| Oracle (hindsight) | 65.20% | 88.89 |

The main router achieves comparable observed accuracy and 27.9% less estimated
energy than always FP16; paired 95% accuracy-difference CI [-0.178, 0.356]
percentage points includes zero. The oracle uses future correctness labels,
and is diagnostic rather than deployable. The high-load study found that
splitting requests among models can reduce batching efficiency and increase
energy. Detailed results and limitations are in [docs/EVALUATION_RESULTS.md](docs/EVALUATION_RESULTS.md)
and [docs/RESEARCH_RESULTS.md](docs/RESEARCH_RESULTS.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `carouter/` | Scoring, serving, embeddings, router and diagnostics |
| `data/` | Benchmark data and preparation/validation notebooks |
| `configs/` | Model revisions and router hyperparameters |
| `scripts/` | Measurement, training, evaluation, analysis and demo |
| `tests/` | Unit tests and fake-server integration tests |
| `results/` | Saved original outputs, figures and evaluation notebook |
| `figures/` | Existing experiment plots |
| `plans/` | Routed traffic plans |
| `slurm/` | NYU HPC job scripts |
| `docs/` | Methodology, interface contracts and runbooks |
| `report/` | Historical collaborative report and figure source (not a new submission) |

## CPU environment

From the repository root, with Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install sentence-transformers
python -m pytest -q
```

The tests use synthetic data and fake vLLM servers where appropriate; they do
not measure real GPU energy. MiniLM requires a pretrained embedding model.
For an offline training smoke test, see the synthetic-cache script and
`tests/test_router.py`.

### Original inference cache

The full raw and scored A100 cache is **not included** in this archive.
Use an authorized copy of the original `cache.zip` (obtained separately)
or regenerate it from the pinned model checkpoints using the HPC procedure
below. Extract the archive into `cache/` so that these paths exist:

```text
cache/fp16.jsonl
cache/int4.jsonl
cache/small.jsonl
```

The corresponding metadata files and raw logs are required for measurement
re-scoring/reproduction. `cache/logprobs_small.jsonl` is included as a saved
result from the original cascade experiment. Do not substitute synthetic
measurements for the original energy values.

### Reproduce the saved held-out comparison

The precomputed exports are under `results/router/` and
`results/evaluation/`. With the full original cache, run:

```bash
python scripts/evaluate_router_results.py --run results/router/three__minilm --out results/evaluation/three__minilm
python scripts/evaluate_router_results.py --run results/router/three__tfidf__none_fp16 --out results/evaluation/three__tfidf__none_fp16
python scripts/evaluate_router_results.py --run results/router/mvp_fp16_int4__tfidf --out results/evaluation/mvp_fp16_int4__tfidf
```

The executed notebook `results/evaluation/Final_Routing_Evaluation_and_Analysis.ipynb`
provides the full analysis. For exact comparison with the saved runs, use the
frozen data, scoring labels, split and router artifacts.

### Train a new router

```bash
python scripts/train_router.py --variants fp16 int4 small --embedder sentence-transformers/all-MiniLM-L6-v2 --cost-metric energy_est_j --tag minilm_reproduction
python scripts/train_router.py --variants fp16 int4 small --embedder tfidf --cost-metric energy_est_j --tag tfidf_reproduction
```
Use a new tag for new runs; do not overwrite historical results. See
`configs/router.yaml` and `docs/ROUTER_RESULTS.md` for the protocol.

### GPU serving and measurement

GPU runs require suitable hardware and the vLLM/NVML environment. Follow
[docs/HPC_SETUP_ROUTED_TRAFFIC.md](docs/HPC_SETUP_ROUTED_TRAFFIC.md),
[docs/MEASUREMENT_BRIEF.md](docs/MEASUREMENT_BRIEF.md), and
[docs/HANDOFF_CACHE.md](docs/HANDOFF_CACHE.md) for setup and measurement.
The original checkpoints and revisions are recorded in `configs/models.yaml`.
The full original cache can be regenerated with the resumable SLURM scripts.
See the research runbooks for routed load, additional classifiers and cascades.
Some exploratory load-aware and task-rule results use test outcomes for policy
selection; treat these as diagnostics, not independent test estimates.

### Demo

```bash
python scripts/demo_app.py --cache cache
```

Open http://localhost:8000. The router predicts on CPU. Stored answers,
latency and energy are shown only when the matching original cache is available.
For genuinely new prompts, live answer generation requires the optional
model-server URLs (see `python scripts/demo_app.py --help`).
