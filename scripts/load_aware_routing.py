"""Load-aware routing experiment.

Uses the correctness router's test-split P(correct) (predictions.csv), the
bs=1 per-prompt energy from the cache, and the concurrency sweep to evaluate
routing policies at system loads L in {1, 8, 32, 64}:

  load_blind  utility routing with bs=1 costs (what a standard router does)
  load_aware  utility routing with costs at the load each variant will see
              (fixed point between routing mix and per-variant batch size)
  always_<v>  one variant serves everything (batch = L)
  task_level  one variant per dataset, all 27 assignments
  oracle      cheapest correct variant per prompt

Every policy is scored with the same load-dependent cost model
(carouter/load.py). Frontiers are compared without picking points on test.

    python scripts/load_aware_routing.py --pred results/router/three__tfidf__none_fp16 \
        --cache cache --sweep results --out results/router/load_aware
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402
from carouter.load import SweepCurves, evaluate, load_aware_choice, utility_choice  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default="results/router/three__tfidf__none_fp16")
ap.add_argument("--router", default="correctness")
ap.add_argument("--cache", default="cache")
ap.add_argument("--sweep", default="results")
ap.add_argument("--cost-metric", default="energy_est_j")
ap.add_argument("--loads", type=float, nargs="*", default=[1, 8, 32, 64])
ap.add_argument("--out", default="results/router/load_aware")
ap.add_argument("--tol", type=float, default=0.01)
a = ap.parse_args()

pdir, out = Path(a.pred), Path(a.out); out.mkdir(parents=True, exist_ok=True)
summ = json.loads((pdir / "summary.json").read_text())
order = summ["variants_cost_order"]
pred = pd.read_csv(pdir / "predictions.csv").set_index("id")
Pc = pred[[f"p_{a.router}_{v}" for v in order]].to_numpy()
C1 = np.zeros((len(pred), len(order))); Y = np.zeros_like(C1, dtype=bool)
for j, v in enumerate(order):
    d = pd.DataFrame(read_jsonl(Path(a.cache) / f"{v}.jsonl")).set_index("id").loc[pred.index]
    C1[:, j] = d[a.cost_metric].to_numpy(float); Y[:, j] = d["correct"].astype(bool).to_numpy()
ds = pred["dataset"].to_numpy(); names = sorted(set(ds))
curves = SweepCurves(a.sweep, order)
train_unit = np.array([summ["train_costs"][v] for v in order])
lams = np.concatenate([[0.0], np.geomspace(1e-3, 5, 60)])
oracle = np.where(Y.any(1), Y.argmax(1), 0)

rows = []
for L in a.loads:
    for lam in lams:
        rows.append({"load": L, "policy": "load_blind", "knob": lam,
                     **evaluate(C1, Y, utility_choice(Pc, train_unit, lam), order, curves, L)})
        rows.append({"load": L, "policy": "load_aware", "knob": lam,
                     **evaluate(C1, Y, load_aware_choice(Pc, C1, order, curves, L, lam),
                                order, curves, L)})
    for j, v in enumerate(order):
        rows.append({"load": L, "policy": f"always_{v}",
                     **evaluate(C1, Y, np.full(len(pred), j), order, curves, L)})
    for combo in itertools.product(range(len(order)), repeat=len(names)):
        m = dict(zip(names, combo))
        rows.append({"load": L, "policy": "task_level",
                     "knob": "|".join(f"{n}={order[m[n]]}" for n in names),
                     **evaluate(C1, Y, np.array([m[x] for x in ds]), order, curves, L)})
    rows.append({"load": L, "policy": "oracle", **evaluate(C1, Y, oracle, order, curves, L)})
res = pd.DataFrame(rows)
res.to_csv(out / "load_aware_points.csv", index=False)


def front(g):
    g = g.sort_values(["mean_cost", "accuracy"], ascending=[True, False])
    best, keep = -1.0, []
    for i, r in g.iterrows():
        if r.accuracy > best + 1e-12:
            keep.append(i); best = r.accuracy
    return g.loc[keep]


def cheapest_at(g, target):
    ok = g[g.accuracy >= target - 1e-12]
    return ok.loc[ok.mean_cost.idxmin()] if len(ok) else None


summary = []
for L, g in res.groupby("load"):
    top = g[g.policy == f"always_{order[-1]}"].iloc[0]
    target = top.accuracy - a.tol
    row = {"load": L, "target_acc": target, f"always_{order[-1]}_cost": top.mean_cost}
    for v in order:
        r = g[g.policy == f"always_{v}"].iloc[0]
        row[f"always_{v}_acc"], row[f"always_{v}_cost"] = r.accuracy, r.mean_cost
    for pol in ["load_blind", "load_aware", "task_level"]:
        c = cheapest_at(g[g.policy == pol], target)
        if c is not None:
            row[f"{pol}_cost"] = c.mean_cost; row[f"{pol}_acc"] = c.accuracy
            row[f"{pol}_mix"] = " ".join(f"{v}={c[f'frac_{v}']:.2f}" for v in order)
            row[f"{pol}_saving_vs_top"] = 1 - c.mean_cost / top.mean_cost
    o = g[g.policy == "oracle"].iloc[0]
    row["oracle_acc"], row["oracle_cost"] = o.accuracy, o.mean_cost
    summary.append(row)
summ_df = pd.DataFrame(summary)
summ_df.to_csv(out / "load_aware_summary.csv", index=False)
pd.set_option("display.width", 250)
show = ["load", "target_acc"] + [c for c in summ_df if c.startswith("always_") and c.endswith("_cost")] + \
       ["load_blind_cost", "load_aware_cost", "task_level_cost", "load_blind_mix", "load_aware_mix",
        "task_level_mix", "load_blind_saving_vs_top", "load_aware_saving_vs_top"]
print(summ_df[[c for c in show if c in summ_df]].round(3).to_string(index=False))

# ---- figure ----
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(1, len(a.loads), figsize=(4.2 * len(a.loads), 3.8), sharey=True)
for ax, (L, g) in zip(np.atleast_1d(axes), res.groupby("load")):
    for pol, st in [("load_blind", "--"), ("load_aware", "-"), ("task_level", ":")]:
        f = front(g[g.policy == pol])
        ax.step(f.mean_cost, f.accuracy, st, where="post", lw=1.6, label=pol.replace("_", "-"))
    for v, mk in zip(order, ["o", "s", "^"]):
        r = g[g.policy == f"always_{v}"].iloc[0]
        ax.scatter(r.mean_cost, r.accuracy, marker=mk, color="black", zorder=3, s=30)
        ax.annotate(v, (r.mean_cost, r.accuracy), textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.set_xscale("log"); ax.set_title(f"{int(L)} concurrent requests", fontsize=10)
    ax.set_xlabel("Energy per query (J, log scale)"); ax.grid(alpha=0.3)
np.atleast_1d(axes)[0].set_ylabel("Accuracy"); np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(out / "load_aware_frontiers.png", dpi=150); fig.savefig(out / "load_aware_frontiers.pdf")
print("results ->", out)
