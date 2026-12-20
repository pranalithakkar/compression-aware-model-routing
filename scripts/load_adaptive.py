"""Load-adaptive routing: pick the serving policy per load level.

Each candidate policy (single models, per-task rule, routers at different
knobs) is a fixed assignment of prompts to variants. Its ACCURACY does not
depend on load (greedy decoding; taken on the full test split from the
plans). Its ENERGY does, and the best policy changes with load. The adaptive
policy picks, at each load L, the candidate with the lowest PREDICTED energy
among those meeting an accuracy target.

Cost model (deployable: needs single-model sweeps and one calibration policy,
not a measurement of every policy at every load):

    E(policy, L) = h(policy) * sum_v f_v * c_v * kappa_v * r_v(L * f_v)

  f_v      share of the policy's prompts sent to v
  c_v      mean bs=1 cache energy of the prompts it sends to v
  kappa_v  measured solo bs=1 energy / cache energy of v on the sample
  r_v(b)   measured solo energy ratio E_v(b) / E_v(1), log-log interpolated
  h        1 for one model; for co-located mixes, a hosting factor fit on ONE
           calibration policy (default task_rule) across loads

The model is validated on the other routed policies, never refit on them.
Outcomes use MEASURED energy: the adaptive choice at each load, against the
best fixed policy and the per-load best (measured) under several load mixes.

    python scripts/load_adaptive.py --runs results/routed_load --plans plans/routing_plans.json plans/routing_plans_v2.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="results/routed_load")
ap.add_argument("--plans", nargs="+", default=["plans/routing_plans.json"])
ap.add_argument("--cache", default="cache")
ap.add_argument("--cost-metric", default="energy_est_j")
ap.add_argument("--calibrate-on", default="task_rule")
ap.add_argument("--margin", default="auto",
                help="consolidation margin: pick a co-located mix only if its predicted energy is below the best "
                     "single-model option by more than this fraction; 'auto' = the calibration fit's largest "
                     "relative residual (the model's own error), 0 = always trust the point prediction")
ap.add_argument("--hosting", choices=["scalar", "per_load"], default="scalar",
                help="co-location factor h: one number, or one per load level (both fit on --calibrate-on only)")
ap.add_argument("--slack", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02],
                help="accuracy targets: always-fp16 full-test accuracy minus these")
ap.add_argument("--out", default="results/routed_load/load_adaptive")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

runs = pd.concat([pd.read_csv(f) for f in sorted(Path(a.runs).glob("runs_*.csv"))], ignore_index=True)
meas = runs.groupby(["policy", "load"]).energy_per_query_j.mean().unstack()      # policy x load
meas_sd = runs.groupby(["policy", "load"]).energy_per_query_j.std().unstack()
loads = sorted(meas.columns)

plans, order, prompts = {}, None, None
for pf in a.plans:
    P = json.loads(Path(pf).read_text())
    order = order or P["order"]; prompts = prompts or P["prompts"]
    for p in P["plans"]:
        plans.setdefault(p["policy"], p)          # assignment is the same at every load except router_aware
acc = {k: p["predicted_full_test"]["accuracy"] for k, p in plans.items()}
ids = [r["id"] for r in prompts]
cache = {v: pd.DataFrame(read_jsonl(Path(a.cache) / f"{v}.jsonl")).set_index("id").loc[ids, a.cost_metric]
         for v in order}

# solo curves r_v(b) and kappa_v from the measured single-model runs
solo = {v: meas.loc[f"always_{v}"] for v in order if f"always_{v}" in meas.index}
missing = [v for v in order if v not in solo]
if missing:
    sys.exit(f"need solo runs for {missing}")
logb = np.log(loads)
def r(v, b):
    return float(np.exp(np.interp(np.log(max(b, 1.0)), logb, np.log(solo[v].to_numpy() / solo[v][1]))))
kappa = {v: solo[v][1] / cache[v].mean() for v in order}


def raw_pred(policy, L):
    p = plans[policy]
    if policy == "router_aware":                  # its assignment differs per load
        p = next(q for pf in a.plans for q in json.loads(Path(pf).read_text())["plans"]
                 if q["policy"] == policy and q["load"] == L)
    assign = np.array([p["assign"][i] for i in ids])
    e = 0.0
    for v in order:
        m = assign == v
        if m.any():
            e += m.mean() * cache[v][m].mean() * kappa[v] * r(v, L * m.mean())
    return e, len(set(assign)) > 1


cands = [k for k in meas.index if k in plans and k != "oracle"]
raw = {(k, L): raw_pred(k, L) for k in cands for L in loads}
cal = a.calibrate_on
hL = {L: meas.loc[cal, L] / raw[(cal, L)][0] for L in loads}
if a.hosting == "scalar":
    hL = {L: float(np.mean(list(hL.values()))) for L in loads}
h = float(np.mean(list(hL.values())))
pred = {(k, L): e * (hL[L] if mixed else 1.0) for (k, L), (e, mixed) in raw.items()}
is_mixed = {k: raw[(k, loads[0])][1] for k in cands}
resid = [abs(meas.loc[cal, L] / pred[(cal, L)] - 1) for L in loads]
margin = max(resid) if a.margin == "auto" else float(a.margin)


def pick(feas, L):
    """Lowest predicted energy, but a co-located mix must beat the best single-model option by `margin`."""
    singles = [k for k in feas if not is_mixed[k]]
    best = min(feas, key=lambda k: pred[(k, L)])
    if is_mixed[best] and singles:
        s1 = min(singles, key=lambda k: pred[(k, L)])
        if pred[(best, L)] > (1 - margin) * pred[(s1, L)]:
            return s1
    return best

val_rows = []
for k in cands:
    for L in loads:
        val_rows.append({"policy": k, "load": L, "measured_j": meas.loc[k, L], "predicted_j": pred[(k, L)],
                         "ratio": pred[(k, L)] / meas.loc[k, L], "used_for_calibration": k == cal})
val = pd.DataFrame(val_rows); val.to_csv(out / "cost_model_validation.csv", index=False)
held = val[~val.used_for_calibration & val.policy.isin([c for c in cands if not c.startswith("always_")])]
print(f"hosting factor ({a.hosting}, fit on {cal}): " + ", ".join(f"L{L}:{hL[L]:.2f}" for L in loads) + "; kappa = " + ", ".join(f"{v}:{kappa[v]:.2f}" for v in order))
print(f"consolidation margin = {margin:.3f}")
print(f"cost model on held-out routed policies: median |error| {100 * np.median(np.abs(held.ratio - 1)):.1f}%, "
      f"max {100 * np.max(np.abs(held.ratio - 1)):.1f}% over {len(held)} (policy, load) points")

mixes = {"uniform": [0.25, 0.25, 0.25, 0.25], "mostly_low": [0.4, 0.3, 0.2, 0.1], "mostly_high": [0.1, 0.2, 0.3, 0.4]}
fp_acc = acc["always_fp16"]
res = []
for s in a.slack:
    target = fp_acc - s
    feas = [k for k in cands if acc[k] >= target - 1e-12]
    choice = {L: pick(feas, L) for L in loads}
    best_meas = {L: min(feas, key=lambda k: meas.loc[k, L]) for L in loads}
    for mname, w in mixes.items():
        w = np.array(w)
        fixed = {k: float(np.dot(w, [meas.loc[k, L] for L in loads])) for k in feas}
        best_fixed = min(fixed, key=fixed.get)
        adaptive = float(np.dot(w, [meas.loc[choice[L], L] for L in loads]))
        lower = float(np.dot(w, [meas.loc[best_meas[L], L] for L in loads]))
        fp = float(np.dot(w, [meas.loc["always_fp16", L] for L in loads]))
        std = {k: fixed[k] for k in ("router_blind", "minilm_tol0", "minilm_tol0.01") if k in fixed}
        res.append({"slack": s, "target_acc": target, "mix": mixes and mname, "feasible": " ".join(feas),
                    "adaptive_choice": " ".join(f"{L}:{choice[L]}" for L in loads),
                    "adaptive_j": adaptive, "best_fixed": best_fixed, "best_fixed_j": fixed[best_fixed],
                    "per_load_best_j": lower, "always_fp16_j": fp,
                    "adaptive_vs_best_fixed": adaptive / fixed[best_fixed] - 1,
                    "adaptive_vs_fp16": adaptive / fp - 1, "regret_vs_per_load_best": adaptive / lower - 1,
                    **{f"{k}_vs_adaptive": v / adaptive - 1 for k, v in std.items()}})
res = pd.DataFrame(res); res.to_csv(out / "load_adaptive_summary.csv", index=False)
pd.set_option("display.width", 250)
print("\nFull-test accuracy of candidates:", {k: round(acc[k], 3) for k in cands})
cols = ["slack", "mix", "adaptive_choice", "best_fixed", "adaptive_j", "best_fixed_j", "adaptive_vs_best_fixed",
        "adaptive_vs_fp16", "regret_vs_per_load_best"] + [c for c in res if c.endswith("_vs_adaptive")]
print(res[cols].round(3).to_string(index=False))
print("->", out)
