# Router results (first real run)

Data: the original measured cache (15,000 prompts × fp16 / int4 / small, bs=1), cost =
`energy_est_j`. Stratified 70/30 train/test split by dataset (test n = 4,500).
Inside train, 20% is held out to choose operating points, which are then
reported once on test.

**Embedder: TF-IDF + SVD** for §1–6; MiniLM results are in §7.

Files: `results/router/<run>/` (`summary.json`, `operating_points.csv`,
`predictions.csv`, `label_stats.csv`, `task_shift.csv`, `task_level_front.json`).

## Fixed references (test split)

| Policy | Accuracy | J / query |
|---|---|---|
| always fp16 | 0.595 | 294.4 |
| always int4 | 0.586 | 130.7 |
| always small | 0.480 | 74.2 |

Cheapest-correct labels (whole cache): small 7,273 · int4 2,243 · fp16 5,484.
That fp16 count includes 5,125 prompts that no variant solves, 3,939 of them NQ.

## 1. MVP: fp16 vs int4

- Router quality: P(correct) AUC 0.887 / 0.888; label accuracy 0.824 vs a
  0.586 majority baseline.
- Matching fp16 accuracy exactly (tolerance 0): 0.595 at 245.3 J, which is
  **−17% energy** (13% of prompts go to int4).
- With 1 point of tolerance, the router selects **always-int4** (0.586 at
  132.5 J). int4 is only 0.9 points behind fp16, so a two-variant router has
  little room: plain int4 is the right answer.

## 2. Three variants (small / int4 / fp16), correctness router, threshold policy

| Tolerance (val) | Test accuracy | J / query | vs fp16 | Mix small / int4 / fp16 |
|---|---|---|---|---|
| 0 | 0.595 | 283.6 | −3.7% | 0.00 / 0.03 / 0.97 |
| 0.01 | 0.591 | 169.3 | −42.5% | 0.04 / 0.24 / 0.72 |
| 0.02 | 0.574 | 128.2 | −56.5% | 0.14 / 0.24 / 0.62 |

The other router and policy are within ±1 point of these (`summary.json["selected"]`).
All energy figures include router overhead.

## 3. The key comparison: does per-prompt routing beat per-task routing?

A rule that picks **one fixed variant per dataset**, with random mixing
between such rules, is the strongest simple baseline. We computed it on the
test split, which is optimistic for the baseline. Its frontier passes through:

- gsm8k=int4, mmlu=int4, nq=int4: 0.586 at 130.7 J
- gsm8k=int4, mmlu=fp16, nq=fp16: **0.592 at 142.2 J**
- all fp16: 0.595 at 294.4 J

Against that frontier, the learned router's best gain anywhere on its sweep is
**+0.2 points**. At the val-selected operating points it is 0.1–1.0 points
*below* the frontier. So **with TF-IDF features, the router learns little
beyond which task a prompt belongs to.** The reason:

| | small | int4 | fp16 |
|---|---|---|---|
| AUC, all prompts | 0.835 | 0.887 | 0.888 |
| AUC of a dataset-only predictor | 0.806 | 0.861 | 0.861 |
| AUC within GSM8K | 0.597 | 0.649 | 0.612 |
| AUC within MMLU | 0.655 | 0.655 | 0.686 |
| AUC within NQ | 0.619 | 0.612 | 0.589 |

The high overall AUC comes mostly from task identity. Within a task, the
difficulty signal is weak (0.59–0.69). The oracle shows large headroom: 2.8×
less energy than fp16 at higher accuracy (the saved `cache_stats.json`). The
router doesn't yet capture it, because the prompts it should send to a cheaper
model are hard to tell apart from the text alone.

## 4. Unsolvable prompts: `none_policy`

Labeling the 5,125 unsolvable prompts `cheapest` instead of `fp16` makes the
cheapest-label router collapse. Its label accuracy (0.828) equals the
majority class, and its small-variant AUC drops to 0.36. Every label of
"small" then mostly means "nobody can answer this". The correctness router
doesn't use labels and is unaffected (identical numbers). **Keep
`none_policy: most_expensive`** for the label router, or use the correctness
router.

## 5. Task shift (leave one dataset out; same test prompts in both conditions)

| Held out | Condition | AUC small / int4 / fp16 | Calibration gap small / int4 / fp16 | Acc @ τ=0.5 | J @ τ=0.5 |
|---|---|---|---|---|---|
| GSM8K | in-dist | 0.60 / 0.65 / 0.61 | +0.02 / −0.01 / −0.01 | 0.773 | 206 |
| GSM8K | shifted | 0.48 / 0.62 / 0.58 | **−0.45 / −0.44 / −0.36** | 0.937 | **593** |
| MMLU | in-dist | 0.66 / 0.66 / 0.69 | −0.01 / +0.02 / +0.03 | 0.611 | 10.8 |
| MMLU | shifted | 0.57 / 0.54 / 0.53 | −0.24 / +0.01 / +0.02 | 0.671 | 13.5 |
| NQ | in-dist | 0.62 / 0.61 / 0.59 | +0.01 / −0.01 / +0.00 | 0.160 | 39.9 |
| NQ | shifted | 0.53 / 0.55 / 0.56 | **+0.64 / +0.66 / +0.69** | **0.084** | 11.8 |

On an unseen task the ranking signal falls to near chance. More importantly,
**calibration breaks**: the router carries over the base rates of the tasks it
saw.

- **GSM8K held out:** it is far too pessimistic and sends prompts to fp16, at
  2.9× the energy.
- **NQ held out:** it is far too optimistic and sends prompts to small, which
  halves accuracy.

A deployed router needs per-task recalibration, or a fallback for unfamiliar
inputs.

## 6. Overhead

Router overhead with TF-IDF on this CPU is **31 ms per query** (p95 34 ms):
30 ms to embed, about 1 ms to classify. That is about 1.7 J at GPU idle power.
It is small next to GSM8K generation (2.7 s at fp16) but not next to short
MMLU or NQ answers. It is included in all numbers above.

## 7. MiniLM embedder (default; run on a laptop CPU)

Results in `results/router/three__minilm/`. Same split, protocol and cost (`energy_est_j`).

| Target (chosen on val) | TF-IDF (correctness, threshold) | MiniLM (correctness, threshold) | MiniLM (label router, utility) |
|---|---|---|---|
| match fp16 | 0.595 at 283.6 J (−3.7%) | **0.596 at 212.3 J (−27.9%)** | 0.595 at 205.3 J (−30.2%) |
| within 1 point | 0.591 at 169.3 J (−42.5%) | 0.586 at 144.7 J (−50.8%) | 0.588 at 138.3 J (−53.0%) |
| within 2 points | 0.574 at 128.2 J (−56.5%) | 0.580 at 134.2 J (−54.4%) | 0.587 at 133.9 J (−54.5%) |

- **MiniLM is the first router to match fp16 accuracy with real savings (28–30%).**
  The per-task rule can't: its only way to reach 0.595 is all-fp16.
- **Versus the per-task rule at the same or lower cost** (`task_level_baseline.py`),
  gains range from −0.7 to +0.3 points. That is a tie within noise; the standard
  error on 4,500 prompts is about ±0.7 points. The single +1.2 row is a cost-cutoff
  artifact: it sits just below always-int4's cost.
- **The difficulty signal did not improve.** Within-task AUC is 0.57–0.65 (TF-IDF
  0.59–0.69); overall AUC 0.83–0.88. The gain at the top comes from better-calibrated
  probabilities, not from better per-prompt difficulty detection.
- **Overhead:** 17–18 ms per query (TF-IDF: 31 ms).
- **Task shift is worse with MiniLM** (`three__minilm/task_shift.csv`, correctness
  router). On an unseen task the ranking is near chance (AUC 0.48–0.57) and the
  calibration error grows:

  | Held out | Calibration gap TF-IDF | Calibration gap MiniLM | Energy at τ=0.5 vs in-dist, TF-IDF | MiniLM |
  |---|---|---|---|---|
  | GSM8K | −0.36 to −0.45 | −0.61 to −0.76 | 2.9× | 4.0× (816 vs 206 J) |
  | MMLU | −0.24 to +0.02 | −0.34 to −0.42 | 1.2× | 2.3× |
  | NQ | +0.64 to +0.69 | +0.65 to +0.71 | ≈ same | ≈ same |

  MiniLM separates tasks more sharply, so it extrapolates with more confidence
  and more error. A stronger embedder helps in-distribution and hurts under
  shift, which makes the few-shot recalibration fix (RESEARCH_RESULTS §3) more
  important. (That experiment used TF-IDF; repeating it with MiniLM is a
  natural follow-up.)

Conclusion unchanged: with text embeddings, per-prompt routing matches but does
not beat a per-task rule. The levers are load (RESEARCH_RESULTS §1) and
answer-level confidence (§2, Finding 7).

## What to say on the slides

1. **Headroom is large:** an oracle uses 2.8× less energy than fp16 at higher accuracy.
2. **A learned router matches fp16 accuracy at 28% less energy (MiniLM)**, or
   −43–51% for ≤1 point. But a per-task rule (int4 for GSM8K, fp16 elsewhere)
   does as well below the top. With text features, task identity is the signal
   and per-prompt difficulty is weak.
3. **Two variants:** just use int4.
4. **Task shift breaks calibration**, not only ranking.
5. **Label design matters:** unsolvable prompts must not be labeled "cheapest".

## Still to do

- ~~MiniLM run and task shift~~ done (§7). Follow-up: few-shot recalibration with MiniLM.
