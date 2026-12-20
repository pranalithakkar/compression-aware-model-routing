"""Analyze the real routed-traffic experiment (scripts/routed_load.py output).

For each load, compares every policy's MEASURED energy per query and accuracy
with (a) the best single-model deployment at that load and (b) the offline
model's prediction (carouter/load.py, one GPU per variant).

    python scripts/analyze_routed_load.py --dir results/routed_load
Writes <dir>/routed_load_summary.csv and routed_load_measured.png
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/routed_load")
ap.add_argument("--tol", type=float, default=0.01, help="accuracy slack vs always_fp16 for 'matched'")
a = ap.parse_args()
d = Path(a.dir)

runs = pd.concat([pd.read_csv(f) for f in sorted(d.glob("runs_*.csv"))], ignore_index=True)
if runs.n_failed.sum():
    print(f"WARNING: {int(runs.n_failed.sum())} failed requests across runs (excluded from accuracy)")
agg = (runs.groupby(["policy", "load", "mode"])
       .agg(accuracy=("accuracy", "mean"), predicted_accuracy=("predicted_accuracy", "first"),
            energy_j=("energy_per_query_j", "mean"), energy_sd=("energy_per_query_j", "std"),
            dyn_energy_j=("dyn_energy_per_query_j", "mean"), model_j=("model_predicted_j", "first"),
            e2e_p95_s=("e2e_p95_s", "mean"), rps=("requests_per_s", "mean"), repeats=("repeat", "nunique"))
       .reset_index())

rows = []
for L, g in agg.groupby("load"):
    fp = g[g.policy == "always_fp16"]
    fp_e = fp.energy_j.iloc[0] if len(fp) else np.nan
    fp_acc = fp.accuracy.iloc[0] if len(fp) else np.nan
    singles = g[g.policy.str.startswith("always_")]
    ok = singles[singles.accuracy >= fp_acc - a.tol - 1e-12]
    best = ok.loc[ok.energy_j.idxmin()] if len(ok) else None
    for _, r in g.iterrows():
        rows.append({**r.to_dict(),
                     "vs_always_fp16": r.energy_j / fp_e if fp_e == fp_e else np.nan,
                     "best_single_within_tol": best.policy if best is not None else None,
                     "vs_best_single": r.energy_j / best.energy_j if best is not None else np.nan,
                     "measured_over_model": r.energy_j / r.model_j if r.model_j else np.nan,
                     "acc_minus_predicted": r.accuracy - r.predicted_accuracy})
res = pd.DataFrame(rows).sort_values(["load", "energy_j"])
res.to_csv(d / "routed_load_summary.csv", index=False)
pd.set_option("display.width", 220)
cols = ["load", "policy", "mode", "accuracy", "energy_j", "vs_always_fp16", "vs_best_single",
        "best_single_within_tol", "model_j", "measured_over_model", "acc_minus_predicted", "e2e_p95_s", "repeats"]
print(res[cols].round(3).to_string(index=False))

print("\nHeadline: routed policies vs the best single model at matched accuracy (ratio < 1 = routing saves energy)")
for L, g in res.groupby("load"):
    parts = [f"{r.policy}={r.vs_best_single:.2f}" for _, r in g.iterrows() if not r.policy.startswith("always_")]
    print(f"  L={L}: best single = {g.best_single_within_tol.iloc[0]}; " + ", ".join(parts))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
loads = sorted(res.load.unique())
fig, axes = plt.subplots(1, len(loads), figsize=(4.2 * len(loads), 3.8), sharey=True)
mk = {"always_fp16": "^", "always_int4": "s", "always_small": "o", "oracle": "*",
      "task_rule": "D", "router_blind": "X", "router_aware": "P"}
for ax, L in zip(np.atleast_1d(axes), loads):
    g = res[res.load == L]
    for _, r in g.iterrows():
        ax.errorbar(r.energy_j, r.accuracy, xerr=r.energy_sd if r.energy_sd == r.energy_sd else None,
                    marker=mk.get(r.policy, "."), ms=8, ls="none",
                    color="black" if r.policy.startswith("always_") else None, label=r.policy)
    ax.set_xscale("log"); ax.set_title(f"{L} concurrent requests (measured)", fontsize=10)
    ax.set_xlabel("Energy per query (J, log)"); ax.grid(alpha=0.3)
np.atleast_1d(axes)[0].set_ylabel("Accuracy")
h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
np.atleast_1d(axes)[-1].legend(h, l, fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(d / "routed_load_measured.png", dpi=150); fig.savefig(d / "routed_load_measured.pdf")
print("->", d / "routed_load_summary.csv")
