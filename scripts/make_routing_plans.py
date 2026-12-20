"""Build the routing plans for the real routed-traffic experiment.

Picks a stratified sample of TEST-split prompts and, for every policy and load,
records which variant serves each prompt. Plans come from decisions already
made offline, so the GPU run only executes them:

  always_<v>     every prompt to v                  (run in SOLO mode: v alone on the GPU)
  oracle         cheapest variant that is correct   (upper bound; uses labels)
  task_rule      gsm8k=int4, mmlu=fp16, nq=fp16     (best per-task rule near fp16 accuracy)
  router_blind   correctness router, threshold policy, knob chosen on VALIDATION
                 (summary.json "selected", tolerance 0.01); load-independent
  router_aware   load-aware utility router; lambda per load = cheapest point within
                 `--tol` of always-fp16 accuracy on the full test split

Decisions for router_* and oracle are made on the full test split (4,500
prompts) and then restricted to the sample, so the routing mix is the one the
policy really produces. The plan also stores the offline model's PREDICTED
accuracy and energy (carouter/load.py, one GPU per variant) for comparison.

    python scripts/make_routing_plans.py --cache cache --out plans/routing_plans.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402
from carouter.load import SweepCurves, evaluate, load_aware_choice  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default="results/router/three__tfidf__none_fp16")
ap.add_argument("--cache", default="cache")
ap.add_argument("--sweep", default="results")
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--n-per-dataset", type=int, default=128)
ap.add_argument("--loads", type=int, nargs="*", default=[1, 8, 32, 64])
ap.add_argument("--tol", type=float, default=0.01)
ap.add_argument("--cost-metric", default="energy_est_j")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="plans/routing_plans.json")
ap.add_argument("--extra-router", nargs="*", default=[],
                help="NAME=RESULTS_DIR of another trained router (predictions.csv + summary.json); adds "
                     "threshold policies NAME_tol<t> with the knob chosen on validation in its summary")
ap.add_argument("--extra-tols", type=float, nargs="*", default=[0.0, 0.01])
ap.add_argument("--only-extra", action="store_true", help="write only the extra routers' plans (same prompts)")
a = ap.parse_args()

pdir = Path(a.pred)
summ = json.loads((pdir / "summary.json").read_text())
order = summ["variants_cost_order"]                    # cheapest first
pred = pd.read_csv(pdir / "predictions.csv").set_index("id")
ids = pred.index.to_numpy(); ds = pred["dataset"].to_numpy()
Pc = pred[[f"p_correctness_{v}" for v in order]].to_numpy()
C1 = np.zeros((len(ids), len(order))); Y = np.zeros_like(C1, dtype=bool)
for j, v in enumerate(order):
    d = pd.DataFrame(read_jsonl(Path(a.cache) / f"{v}.jsonl")).set_index("id").loc[ids]
    C1[:, j] = d[a.cost_metric].to_numpy(float); Y[:, j] = d["correct"].astype(bool).to_numpy()
curves = SweepCurves(a.sweep, order)
vi = {v: j for j, v in enumerate(order)}

# ---- full-test decisions ----
full = {}
for v in order:
    full[f"always_{v}"] = {L: np.full(len(ids), vi[v]) for L in a.loads}
full["oracle"] = {L: np.where(Y.any(1), Y.argmax(1), 0) for L in a.loads}
rule = {"gsm8k": "int4", "mmlu": "fp16", "nq": "fp16"}
full["task_rule"] = {L: np.array([vi[rule[x]] for x in ds]) for L in a.loads}
sel = next(s for s in summ["selected"] if s["router"] == "correctness"
           and s["policy"] == "threshold" and abs(s["tolerance"] - 0.01) < 1e-9)
tau = sel["knob"]
ok = Pc >= tau
blind = np.where(ok.any(1), ok.argmax(1), len(order) - 1)
full["router_blind"] = {L: blind for L in a.loads}
target = Y[:, vi["fp16"]].mean() - a.tol
lams = np.concatenate([[0.0], np.geomspace(1e-3, 5, 60)])
full["router_aware"], aware_lam = {}, {}
for L in a.loads:
    best = None
    for lam in lams:
        ch = load_aware_choice(Pc, C1, order, curves, L, lam)
        e = evaluate(C1, Y, ch, order, curves, L)
        if e["accuracy"] >= target - 1e-12 and (best is None or e["mean_cost"] < best[0]):
            best = (e["mean_cost"], lam, ch)
    if best is None:                       # nothing meets target: most accurate point
        lam = 0.0; ch = load_aware_choice(Pc, C1, order, curves, L, lam); best = (None, lam, ch)
    full["router_aware"][L], aware_lam[L] = best[2], float(best[1])

for spec in a.extra_router:
    name, rdir = spec.split("=", 1)
    rdir = Path(rdir)
    rs = json.loads((rdir / "summary.json").read_text())
    if rs["variants_cost_order"] != order:
        sys.exit(f"{name}: variant order {rs['variants_cost_order']} differs from {order}")
    rp = pd.read_csv(rdir / "predictions.csv").set_index("id").loc[ids]
    Pe = rp[[f"p_correctness_{v}" for v in order]].to_numpy()
    for t in a.extra_tols:
        s_ = next(x for x in rs["selected"] if x["router"] == "correctness" and x["policy"] == "threshold"
                  and abs(x["tolerance"] - t) < 1e-9)
        ok_ = Pe >= s_["knob"]
        ch_ = np.where(ok_.any(1), ok_.argmax(1), len(order) - 1)
        full[f"{name}_tol{t:g}"] = {L: ch_ for L in a.loads}
        print(f"extra policy {name}_tol{t:g}: tau={s_['knob']:.4f} (chosen on validation)")

# ---- stratified sample of the test split ----
rng = np.random.default_rng(a.seed)
pick = np.sort(np.concatenate([rng.choice(np.where(ds == d)[0], a.n_per_dataset, replace=False)
                               for d in sorted(set(ds))]))
sub = {r["id"]: r for r in read_jsonl(a.subsets)}
prompts = [{"id": ids[i], "dataset": ds[i], "prompt": sub[ids[i]]["prompt"],
            "reference": sub[ids[i]]["reference"], "max_new_tokens": sub[ids[i]]["max_new_tokens"]}
           for i in pick]

plans = []
extra_names = {f"{spec.split('=', 1)[0]}_tol{t:g}" for spec in a.extra_router for t in a.extra_tols}
for pol, perL in full.items():
    if a.only_extra and pol not in extra_names:
        continue
    for L in a.loads:
        ch_full = perL[L]
        pred_full = evaluate(C1, Y, ch_full, order, curves, L)    # population mix
        ch = ch_full[pick]
        plans.append({
            "policy": pol, "load": L,
            "mode": "solo" if pol.startswith("always_") else "colocated",
            "solo_variant": pol[len("always_"):] if pol.startswith("always_") else None,
            "assign": {ids[i]: order[c] for i, c in zip(pick, ch)},
            "knob": tau if pol == "router_blind" else aware_lam.get(L) if pol == "router_aware" else None,
            "predicted_full_test_accuracy": pred_full["accuracy"],
            "mix_sample": {v: float((ch == vi[v]).mean()) for v in order},
            "predicted_full_test": pred_full,
            "predicted_sample_accuracy": float(Y[pick, :][np.arange(len(pick)), ch].mean()),
        })

out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"order": order, "loads": a.loads, "cost_metric": a.cost_metric,
                           "router_source": str(pdir), "tau_blind": tau, "lambda_aware": aware_lam,
                           "prompts": prompts, "plans": plans}, indent=1, default=float))
print(f"{len(prompts)} prompts, {len(plans)} (policy, load) plans -> {out}")
for p in plans:
    print(f"  {p['policy']:14s} L={p['load']:<3d} {p['mode']:10s} mix " +
          " ".join(f"{v}={p['mix_sample'][v]:.2f}" for v in order) +
          f" | predicted acc {p['predicted_sample_accuracy']:.3f}, J/q (model) {p['predicted_full_test']['mean_cost']:.1f}")
