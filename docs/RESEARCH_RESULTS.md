# Research results: routing among compressed variants

Builds on `docs/ROUTER_RESULTS.md`. Data: the original measured cache (15,000 prompts ×
fp16 / int4 / small, bs=1, `energy_est_j`) and his concurrency sweep
(1 / 8 / 32 / 64 concurrent requests). Router results use the TF-IDF embedder
on the test split (n = 4,500) unless stated. Everything runs on CPU from the cache.

## Positioning (what is already known)

- Learned routers mostly pick up task-level trends rather than per-query
  difficulty (the "predictability bottleneck"; Rice/Amazon 2026).
  Our §2 of ROUTER_RESULTS confirms this for compressed variants.
- Routers degrade under task-family shift (NeurIPS 2026, tool-calling agents).
- Full- vs low-precision routing has been studied per *step* in agent
  trajectories (Dynamic Mixed-Precision Routing, 2026).

Our contributions below are specific to routing among **compressed variants
of one model**, served on GPUs, with **measured energy under load**.

---

## 1. Routing interacts with batching: routing savings are a low-load effect

**Setup** (`carouter/load.py`, `scripts/load_aware_routing.py`). Each variant
has its own server. With L concurrent requests and routing mix f, variant v
runs at effective concurrency b_v = max(1, L·f_v). Its per-query energy
scales by the measured sweep ratio r_v(b) = E_v(b)/E_v(1), log-log
interpolated. All policies are scored with this same cost model.

**Finding 1: even a perfect router loses its energy advantage under load.**

| Concurrent requests | 1 | 8 | 32 | 64 |
|---|---|---|---|---|
| always fp16 (J/query) | 294.4 | 38.7 | 13.0 | 9.0 |
| oracle router (J/query) | 89.5 | 37.4 | **15.9** | **10.6** |
| oracle / fp16 | 0.30 | 0.97 | **1.23** | **1.18** |

The oracle stays more accurate (0.652 vs 0.595). But it sends 83% of traffic
to small, 15% to int4 and 2% to fp16. That leaves the int4 and fp16 servers
running nearly empty batches, so their queries become expensive. An
independent from-scratch recomputation reproduces these numbers exactly.

**Finding 2: a standard (load-blind) router uses more energy than always-fp16 at
moderate load.** Cheapest operating point within 1 accuracy point of fp16:

| Load | always fp16 | always int4 | load-blind router | load-aware router | per-task rule |
|---|---|---|---|---|---|
| 1 | 294.4 | 130.7 | 154.9 (−47%) | 154.9 (−47%) | 130.7 |
| 8 | 38.7 | 19.3 | **46.3 (+19%)** | 19.3 (−50%) | 19.3 |
| 32 | 13.0 | 9.2 | **15.7 (+21%)** | 9.2 (−29%) | 9.2 |
| 64 | 9.0 | 7.5 | **10.6 (+18%)** | 7.5 (−16%) | 7.5 |

At a 0.5-point target, the load-blind router costs 56.3 / 18.1 / 11.3 J at
loads 8 / 32 / 64, against 38.7 / 13.0 / 9.0 for always-fp16.

**Finding 3: making the router load-aware fixes the worst failure, but isn't
optimal.** We made routing costs reflect the batch each variant will see,
iterating between the routing mix and the costs. This consolidates traffic
onto fewer variants and removes the +18–21% penalty. At tight targets it
still loses to the per-task rule, which naturally splits traffic into at
most three large groups. Designing routers that optimize the mix and the
batching together is open.

**Why it happens:** at bs=1, decoding is memory-bandwidth bound, so smaller
weights mean proportionally less energy. Batching amortizes weight reads,
which shrinks INT4's advantage (int4/fp16 energy ratio: 0.44 → 0.84 from 1
to 64 requests) and makes fragmentation costly.

**Assumptions:** one GPU per variant; unused servers cost nothing; per-prompt
cost scales by the variant-level ratio; flat outside the measured range
(1–64). Counting idle power of hosted-but-unused servers would only
strengthen Finding 1.

Figure: `results/router/load_aware/load_aware_frontiers.png`.

### 1b. Measured with real routed traffic (NYU HPC, A100-SXM4-40GB)

`scripts/routed_load.py`, `results/routed_load/`. 384 test-split prompts × 3 repeats
per (policy, load), 0 failed requests. Two deployments:

- **Single models:** each model alone on the GPU (always-X).
- **Co-located routing:** all three models on one GPU (fp16 / int4 / small at
  0.50 / 0.22 / 0.15 of memory; 34.6 GB used), for oracle, per-task rule,
  standard router and load-aware router.

Energy is the whole board's NVML counter over each run.

**Energy per query relative to always-fp16 (measured):**

| Concurrent requests | 1 | 8 | 32 | 64 |
|---|---|---|---|---|
| oracle router | 0.35 | 0.71 | 0.89 | 0.94 |
| standard router (val-chosen τ) | 0.62 | **1.51** | **1.62** | **1.59** |
| per-task rule | 0.53 | 1.00 | 1.27 | 1.22 |
| load-aware router | 0.56 | 0.60 | 0.88 | 1.06 |
| always int4 (solo) | 0.47 | 0.51 | 0.69 | 0.83 |
| always small (solo) | 0.32 | 0.31 | 0.32 | 0.33 |

Accuracy on the 384-prompt sample: fp16 and int4 0.607, oracle 0.658, the
routed policies 0.596–0.607, small 0.50. Absolute J/query and latency are in
`routed_load_summary.csv`.

**What the measurement confirms and what it corrects:**

1. **Confirmed, and stronger:** a standard router uses 51–62% more energy than
   always-fp16 at 8–64 concurrent requests. The simulation predicted it loses;
   the real penalty is larger than its +19–21% headline.
2. **Corrected:** the simulation (one GPU per model) predicted the oracle
   exceeds fp16 at ≥ 32 requests (1.18–1.23×). Measured on one shared GPU, it
   stays just below (0.89–0.94×). Its saving still collapses, from 65% at
   1 request to 6–11% at 32–64. (We first attributed the gap to GPU sharing;
   the one-GPU-per-model measurement in §1c shows the oracle also stays below
   fp16 there, so the simulation itself overstates the penalty.)
3. **New:** at ≥ 8 requests every routed policy costs more than serving int4
   alone (oracle +14–38%, though about 5 points more accurate). Hosting all
   three models adds 18–29% by itself: the load-aware router routes almost
   everything to int4, yet costs 1.18–1.29× solo int4.
4. **Simulation accuracy:** measured/predicted energy is 0.89–1.16 for single
   models at every load and for routed policies at 1 request. For routed
   mixes under load the model over-predicts by up to 1.5× (e.g. oracle at
   8 requests: 25.1 J measured vs 37.4 J predicted), in both deployments
   (§1c). Use the measurements, not the simulation, for claims about mixes.

Revised headline: **routing's energy savings collapse under load.** A
standard router costs 51–62% more than always-fp16 at 8+ concurrent requests,
and even a perfect router saves only 6–11% at 32–64.

### 1c. One GPU per model (measured, NYU HPC)

`slurm/serve_separate.sbatch`, `results/routed_load_separate/`. Each model is
on its own A100-40GB node, and the routed client sends traffic across the
network. Per-GPU NVML energy is logged on each node and cut to each run's
window (`scripts/attribute_energy.py`). Setup: same 384 prompts, 4 policies ×
4 loads × 3 repeats, 0 failed requests. Idle power is 54–59 W per GPU.
"Active" counts the GPUs that received traffic in a run; "hosted" counts all three.

**Energy per query relative to always-fp16 (solo):**

| Concurrent requests | 1 | 8 | 32 | 64 |
|---|---|---|---|---|
| standard router, separate GPUs | 0.83 | **1.42** | **1.54** | **1.51** |
| standard router, shared GPU (§1b) | 0.62 | 1.51 | 1.62 | 1.59 |
| oracle, separate GPUs | 0.48 | 0.72 | 0.84 | 0.89 |
| oracle, shared GPU | 0.35 | 0.71 | 0.89 | 0.94 |
| per-task rule, separate (active / hosted) | 0.62 / 0.72 | 0.91 / 1.01 | 1.05 / 1.14 | 1.11 / 1.21 |
| load-aware router, separate (active / hosted) | 0.74 / 0.74 | 0.60 / 0.70 | 0.68 / 0.88 | 0.81 / 1.04 |
| always int4 (solo) | 0.47 | 0.51 | 0.69 | 0.83 |

- **The main finding holds in both deployments:** a standard router uses
  42–62% more energy than always-fp16 at 8–64 concurrent requests.
- **Separate GPUs are worse at low load:** at 1 request every GPU the router
  uses idles between requests (standard router 0.83× vs 0.62× shared).
- **Co-location overhead is real:** on separate GPUs the load-aware router,
  which is mostly int4, costs the same as int4 alone (0.98×, active). Sharing
  one GPU added 18–29% (§1b).
- **The simulation's oracle overestimate is not a co-location effect:** the
  oracle stays below fp16 on separate GPUs too (0.84–0.89×).

### 1d. Load-adaptive routing (method)

`scripts/load_adaptive.py`. Candidate policies are fixed prompt-to-model
assignments, each with a load-independent full-test accuracy. At each load
the policy picks the cheapest candidate that meets an accuracy target, using
a cost model that sees only:

- the single-model concurrency curves,
- per-prompt bs=1 cache costs,
- one co-location factor fit on ONE routed policy (the per-task rule).

A co-located mix is chosen only if its predicted saving over the best
single-model option exceeds the model's own calibration error (the
consolidation margin; 25% shared, 34% separate).

- **Cost model:** on the routed policies it was not fit to, median error is
  8.6% (max 23%, 16 points) on the shared GPU and 13% on separate GPUs.
- **Strictest target (match fp16 accuracy, shared GPU, with the two MiniLM
  policies):**
  - It picks the MiniLM router at 1 request and fp16 from 8 up.
  - It is **5–13% cheaper than the best fixed policy** and 20–28% cheaper
    than always-fp16, across uniform, mostly-low and mostly-high load mixes.
  - Regret against the best measured policy at each load is 0.
  - Running the MiniLM router at every load costs 6–15% more.
- **0.5-point target:** it picks the per-task rule at 1 request and fp16
  under load. That is 1–6% cheaper than the best fixed policy (shared GPU);
  on separate GPUs it is within 1% (regret ≤ 2%). Both are 24–41% cheaper
  than fp16. The standard router costs 24–40% more than the adaptive choice.
- **1-point target or looser:** it picks int4 at every load, which is optimal
  (regret 0). The standard router costs 51–100% more.

Limitations: 4 loads, at most 8 candidate policies, one prompt sample. The
margin is the calibration fit's own residual. The method is simple; its point
is that the policy must depend on load.

## 2. Where compression hurts, and why routing between fp16 and int4 has little room

Script: `scripts/quant_flips.py`. Greedy outputs are deterministic: 200 MMLU
prompts × 3 repeats gave identical text. So every flip below is a real
behavior difference, not sampling noise.

**Finding 4: INT4's successes are nearly a subset of FP16's.**

| | fp16 acc | int4 acc | harmful flips (fp16 ✓, int4 ✗) | helpful flips (int4 ✓, fp16 ✗) | P(fp16 ✓ \| int4 ✓) |
|---|---|---|---|---|---|
| all | 0.603 | 0.592 | 3.8% | 2.6% | 0.955 |
| GSM8K | 0.946 | 0.940 | 2.4% | 1.8% | 0.981 |
| MMLU | 0.699 | 0.690 | 4.9% | 4.0% | 0.941 |
| NQ | 0.165 | 0.145 | 4.2% | 2.1% | 0.853 |

An fp16/int4 router can at most recover the 3.8% harmful flips. On top of
that it must predict them.

**Finding 5: harmful flips are barely predictable from the prompt.** 5-fold
CV AUC within each dataset, among prompts fp16 gets right:

| | GSM8K | MMLU | NQ |
|---|---|---|---|
| TF-IDF classifier | 0.646 | 0.627 | 0.576 |
| prompt length alone | **0.679** | 0.601 | 0.472 |

On GSM8K, plain prompt length beats the text classifier.

**Finding 6: compression errors grow with generation length.** On GSM8K, the
int4 harmful-flip rate rises from 1.1% in the shortest quarter of answers to
5.8% in the longest (about 140 → 305 tokens). For small it rises from 8.5% to
34.7%. MMLU answers (about 5 tokens) show no trend. So **predicted output
length** is a more promising routing feature than the prompt's wording.
Figure: `results/router/quant_flips/flips_vs_length.png`.

**Finding 7: agreement between compressed variants is a strong, training-free
confidence signal.** When small and int4 give the same answer, it is correct
98.0% of the time on GSM8K (85.6% overall). When they disagree: 18.0% (10.3%).
A cascade that runs small and int4 and escalates to fp16 on disagreement
reaches **0.606 accuracy vs 0.603 for fp16, at about the same energy** (299.5
vs 295.9 J). On GSM8K it gets 0.952 vs 0.946 at 2% less energy. The signal is
strong, but running two variants at bs=1 eats the savings. Cheaper
first-stage signals (e.g., small's token probabilities) are the natural next
step; the cache doesn't record them.

## 3. Ten labeled examples repair a router on an unseen task

Script: `scripts/fewshot_recal.py` (untuned logistic regression; 5 random
draws per k; repair examples come from the held-out task's TRAIN split).

**Finding 8: task-shift failure is mostly miscalibration, and one offset per
variant fixes it.**

| Held out | Calibration gap, no repair | with 10 examples (offset) | in-distribution router |
|---|---|---|---|
| GSM8K | 0.402 | 0.039 | 0.014 |
| MMLU | 0.144 | 0.028 | 0.018 |
| NQ | 0.643 | 0.020 | 0.011 |

Routing behavior recovers with it:

- **GSM8K held out:** energy at τ = 0.5 drops from 562 J (no repair) to
  224 J with 10 examples and 206 J with 50, matching the in-distribution
  router (207 J at 0.775 accuracy).
- **NQ held out:** accuracy recovers from 0.083 to 0.160, equal to in-distribution.

The offset can't fix ranking (AUC is unchanged by design). Retraining with the
k examples added is no better at small k, and only nudges AUC up at k = 500.
Slope-and-offset (Platt) recalibration can invert the ranking at small k (AUC
< 0.5 observed), so it needs a positivity guard. Figure:
`results/router/fewshot_recal/fewshot_recal.png`.

---

## 4. Stronger routers and a confidence cascade (paper experiments)

`scripts/router_baselines.py`, `results/router/baselines__tfidf_bert/`. One
protocol for every router: train on FIT, choose the knob on VAL (cheapest
within tolerance of always-fp16), report once on TEST (n = 4,500). TF-IDF
features, except BERT.

| Router | Within-task AUC (small / int4 / fp16) | Match fp16 (tol 0): acc, J, vs fp16 | Within 1 pt: acc, J, vs fp16 |
|---|---|---|---|
| logistic regression | 0.62 / 0.63 / 0.62 | 0.590, 233, −21% | 0.584, 138, −53% |
| MLP | 0.62 / 0.63 / 0.63 | 0.590, 235, −20% | 0.589, 228, −23% |
| kNN (RouterBench-style) | 0.63 / 0.59 / 0.60 | 0.590, 194, −34% | 0.583, 130, −56% |
| matrix factorisation (RouteLLM-style) | 0.62 / 0.63 / 0.62 | 0.592, 194, −34% | 0.584, 133, −55% |
| **fine-tuned BERT (RouteLLM-style)** | **0.65 / 0.64 / 0.64** | **0.593, 148, −50%** | 0.585, 131, −56% |
| per-task rule (val-chosen) | — | 0.593, 290, −2% | 0.586, 131, −56% (= all int4) |
| always int4 | — | 0.586, 131, −56% | |

(Utility policy shown; threshold results in `selected.csv`.)

- **Better features help only at the strictest target:** BERT matches fp16
  within 0.2 points at half its energy, far ahead of the per-task rule there.
- **Within 1 point, nothing beats always-int4**, whatever the router. The
  limit is the information in the prompt, not the classifier.

**1.5B confidence cascade** (`scripts/logprob_cascade.py`,
`cache/logprobs_small.jsonl`; 96% of the 1.5B's answers are identical to the
A100 cache). The 1.5B's own mean token log-probability predicts its
correctness with AUC 0.79 overall; within task 0.64–0.69 on GSM8K/MMLU and
0.76–0.79 on NQ. That is a better difficulty signal than any text router.

But to stay within 1 point of fp16, the cascade can accept only 6–15% of the
1.5B's answers. It always pays for the 1.5B first, so it costs 188–208 J
against int4's 134 J. The fp16-backed cascade costs more than fp16 alone.
**At this accuracy target the 1.5B is too weak to be a useful first stage.**

## Summary for the slides

1. **Routing savings are a low-load phenomenon (measured on HPC, §1b).** A
   standard router uses 51–62% more energy than always-fp16 at 8–64
   concurrent requests. Even a perfect router saves only 6–11% at 32–64,
   down from 65% at 1 request. (The one-GPU-per-model simulation in §1
   predicted the oracle would lose outright; on one shared GPU it doesn't quite.)
2. **Compression errors are nested and hard to predict.** INT4 is right only
   where fp16 is right 95.5% of the time. The flips it adds are only weakly
   predictable from the prompt (AUC ≤ 0.65) and concentrate in long generations.
3. **Agreement between compressed variants** is a strong training-free
   confidence signal (98% vs 18% accuracy on GSM8K).
4. **Task-shift failure is miscalibration,** fixable with about 10 labeled
   examples and one offset per variant.

## Limitations

- The load model comes from a 4-point sweep on one A100 with a fixed prompt
  mix. Per-prompt costs are scaled by variant-level ratios.
- TF-IDF features. The MiniLM run is still pending (see ROUTER_RESULTS).
- About 9,000 of the 15,000 prompts come from GSM8K and NQ training splits.
  Treat them as a routing workload, not as benchmark accuracy.
- The few-shot experiment uses untuned classifiers. One seed for the train/test split.

## Reproduce

```bash
python scripts/load_aware_routing.py --pred results/router/three__tfidf__none_fp16
python scripts/quant_flips.py
python scripts/fewshot_recal.py --no-tune
```
