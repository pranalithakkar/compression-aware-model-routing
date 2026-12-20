# Final held-out evaluation — data and evaluation component

**Provenance:** Original evaluation (see `ACKNOWLEDGMENTS.md`)  
**Primary run:** MiniLM, three models; 4,500 held-out prompts (1,500 per dataset).  
**Cost:** `energy_est_j` (joules/query), with the router's estimated GPU-idle energy added; latency and TTFT include average routing latency. GPU inference-only `energy_j` remains separate.

## Methodology and reproduction

The dataset consists of 15,000 unique prompts (5,000 each GSM8K, MMLU, NQ). Frozen model outputs and original scores are used without GPU re-inference or changes to the scorer. We reconstruct the router's stratified fit/validation/test split (8,400/2,100/4,500), verify exported test IDs and baseline references, and independently reproduce all exported test operating points and selected operating points. The validation-selected task rule enumerates the dataset-to-model assignments using validation outcomes only. It assumes dataset identity is supplied. The random baseline is the exact uniform expectation. The oracle minimizes estimated energy among correct variants per prompt; if none are correct, it minimizes energy among all available variants. The oracle is a hindsight reference, not deployable.

From the repository root (with the original measured cache extracted into `cache/`):

```bash
python -m pip install numpy pandas matplotlib scikit-learn pyyaml
python -m unittest discover -s tests -p test_evaluate_baselines.py -v
python scripts/evaluate_router_results.py --run results/router/three__minilm --out results/evaluation/three__minilm
python scripts/evaluate_router_results.py --run results/router/three__tfidf__none_fp16 --out results/evaluation/three__tfidf__none_fp16
python scripts/evaluate_router_results.py --run results/router/mvp_fp16_int4__tfidf --out results/evaluation/mvp_fp16_int4__tfidf
```

Use `results/evaluation/Final_Routing_Evaluation_and_Analysis.ipynb` to reproduce the full tables, supplementary analyses and this writeup. The notebook exports package versions, input ZIP fingerprints and per-run file hashes.

## Main comparison (held-out prompts)

| policy | accuracy_pct | delta_vs_fp16_pp | energy_est_j | energy_saving_pct | e2e_s | latency_speedup |
| --- | --- | --- | --- | --- | --- | --- |
| always_small | 48.044 | -11.422 | 74.215 | 74.792 | 0.379 | 2.575 |
| always_int4 | 58.644 | -0.822 | 130.740 | 55.592 | 0.475 | 2.056 |
| always_fp16 | 59.467 | 0.000 | 294.404 | 0.000 | 0.976 | 1.000 |
| uniform_random_expected | 55.385 | -4.081 | 166.453 | 43.461 | 0.610 | 1.600 |
| oracle_min_prompt_energy | 65.200 | 5.733 | 88.889 | 69.807 | 0.401 | 2.434 |
| router_correctness_threshold_tol_0 | 59.556 | 0.089 | 212.317 | 27.882 | 0.738 | 1.323 |
| router_correctness_threshold_tol_0.01 | 58.578 | -0.889 | 144.720 | 50.843 | 0.538 | 1.815 |
| router_correctness_threshold_tol_0.02 | 57.956 | -1.511 | 134.200 | 54.416 | 0.513 | 1.903 |
| router_correctness_utility_tol_0 | 59.111 | -0.356 | 249.465 | 15.264 | 0.853 | 1.145 |
| router_correctness_utility_tol_0.01 | 58.889 | -0.578 | 152.529 | 48.190 | 0.556 | 1.757 |
| router_correctness_utility_tol_0.02 | 57.911 | -1.556 | 131.698 | 55.266 | 0.494 | 1.978 |
| router_cheapest_label_threshold_tol_0 | 59.489 | 0.022 | 216.345 | 26.514 | 0.752 | 1.299 |
| router_cheapest_label_threshold_tol_0.01 | 58.444 | -1.022 | 137.860 | 53.173 | 0.519 | 1.882 |
| router_cheapest_label_threshold_tol_0.02 | 57.711 | -1.756 | 129.550 | 55.996 | 0.502 | 1.945 |
| router_cheapest_label_utility_tol_0 | 59.489 | 0.022 | 205.348 | 30.250 | 0.718 | 1.360 |
| router_cheapest_label_utility_tol_0.01 | 58.822 | -0.644 | 138.288 | 53.028 | 0.515 | 1.896 |
| router_cheapest_label_utility_tol_0.02 | 58.689 | -0.778 | 133.920 | 54.512 | 0.506 | 1.929 |
| task_val_tol_0 | 59.289 | -0.178 | 289.876 | 1.538 | 0.964 | 1.013 |
| task_val_tol_0.01 | 58.644 | -0.822 | 130.740 | 55.592 | 0.475 | 2.056 |
| task_val_tol_0.02 | 58.644 | -0.822 | 130.740 | 55.592 | 0.475 | 2.056 |

The MiniLM correctness router's validation-selected zero-tolerance threshold policy obtains 59.56% accuracy at 212.32 J/query, compared with 59.47% and 294.40 J/query for always-FP16. This is a 27.9% reduction in estimated energy and a 1.32x latency speedup. The observed accuracy difference is +0.089 percentage points (paired 95% bootstrap CI [-0.178, 0.356]); this does not establish formal statistical equivalence. The zero-tolerance cheapest-label utility policy reaches 59.49% at 205.35 J/query (30.2% less energy than FP16).

Always-INT4 remains a strong practical baseline (58.64% at 130.74 J/query). The learned router does not uniformly dominate INT4 or simple task rules. Compare the same validation tolerances and consult the paired intervals rather than selecting attractive test-only points. See `task_selected.csv` for the exact validation-chosen mappings; the test-enumerated task frontier is a hindsight diagnostic.

## Per-dataset accuracy (%)

| policy | gsm8k | mmlu | nq |
| --- | --- | --- | --- |
| always_fp16 | 94.400 | 68.000 | 16.000 |
| always_int4 | 93.667 | 67.467 | 14.800 |
| always_small | 77.133 | 58.600 | 8.400 |
| uniform_random_expected | 88.400 | 64.689 | 13.067 |
| oracle_min_prompt_energy | 96.933 | 78.067 | 20.600 |
| router_correctness_threshold_tol_0 | 94.667 | 68.000 | 16.000 |
| router_cheapest_label_utility_tol_0 | 94.467 | 68.000 | 16.000 |
| task_val_tol_0 | 94.400 | 67.467 | 16.000 |
| router_correctness_threshold_tol_0.01 | 92.133 | 67.600 | 16.000 |
| task_val_tol_0.01 | 93.667 | 67.467 | 14.800 |

## Correctness overlap (held-out prompts)

| dataset | none_correct | one_correct | two_correct | all_correct |
| --- | --- | --- | --- | --- |
| gsm8k | 46 | 54 | 276 | 1124 |
| mmlu | 329 | 154 | 294 | 723 |
| nq | 1191 | 104 | 131 | 74 |
| all | 1566 | 312 | 701 | 1921 |

## Limitations

- All results refer to a fixed, mixed routing workload and held-out router prompts, not guaranteed unseen official benchmark test examples for Qwen. Original source-split sensitivity is reported separately.
- NQ uses normalized exact match; aliases, ambiguous/time-dependent questions and generated wording can affect measured correctness. Reference compatibility and deterministic rescoring do not establish semantic scoring accuracy. A manual scoring audit was deferred.
- Truncation and parsing failures are included in the frozen correctness labels. See `response_diagnostics.csv` and `routing_errors.csv`.
- Energy is estimated per request from average measured power and latency; learned-router overhead uses a GPU idle-power estimate, not a direct CPU power measurement. Batch-size-one offline costs do not include multi-server scheduling, queueing, or load-dependent batching. The prior load-aware study is separate (`docs/RESEARCH_RESULTS.md`).
- The paired 2,000-replicate percentile bootstrap measures prompt-sampling uncertainty conditional on the frozen models and policies, not variability across training seeds or GPU measurements. Intervals are not adjusted for multiple comparisons.

## Output locations

All tables and Pareto figures are in `results/evaluation/`. Primary figures are `three__minilm/pareto_energy_est_j.pdf` and `three__minilm/pareto_e2e_s.pdf`. Secondary runs are saved separately. The prior independent task-shift, quantization-flip, load and recalibration results remain in their original locations; this evaluation does not rerun them.
