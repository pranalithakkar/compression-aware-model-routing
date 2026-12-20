"""Energy per run for the one-GPU-per-model deployment (slurm/serve_separate.sbatch).

Reads the leader's runs (with wall-clock windows) and every GPU's energy log,
and for each run integrates each GPU's cumulative counter over the run window
(linear interpolation between samples). Two accountings:

  active    GPUs of variants that received traffic in that run (the
            simulation's assumption: idle servers cost nothing)
  hosted    all GPUs of the deployment (they are powered while serving)

Idle power per GPU is measured from the logs in the idle minute before the
first run (all servers loaded, no traffic), so dynamic energy can be reported too.

    python scripts/attribute_energy.py --rdv /scratch/$USER/rdv-123 --solo results/routed_load \
        --out results/routed_load_separate
Writes <out>/runs_separate.csv (energy_per_query_j = active; plus *_hosted columns)
and copies the solo runs beside it, so analyze_routed_load.py and load_adaptive.py
work on <out> unchanged.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--rdv", required=True)
ap.add_argument("--solo", default="results/routed_load", help="folder with runs_solo_*.csv to copy alongside")
ap.add_argument("--out", default="results/routed_load_separate")
ap.add_argument("--idle-window", type=float, default=50.0)
a = ap.parse_args()

rdv, out = Path(a.rdv), Path(a.out); out.mkdir(parents=True, exist_ok=True)
runs = pd.read_csv(rdv / "results" / "runs_separate.csv")
logs = {p.stem[len("energy_"):]: pd.read_csv(p).sort_values("time") for p in rdv.glob("energy_*.csv")}
if not logs:
    raise SystemExit(f"no energy_*.csv in {rdv}")
mix_cols = [c for c in runs if c.startswith("mix_")]
missing = {c[4:] for c in mix_cols} - set(logs)
if missing:
    raise SystemExit(f"no energy log for {sorted(missing)}")


def energy(v, t0, t1):
    g = logs[v]
    if t0 < g.time.iloc[0] or t1 > g.time.iloc[-1]:
        raise ValueError(f"run window outside {v}'s log")
    e = np.interp([t0, t1], g.time, g.energy_j)
    return float(e[1] - e[0])


first = runs.t_start_epoch.min()
idle_w = {v: energy(v, first - a.idle_window - 2, first - 2) / a.idle_window for v in logs}
rows = []
for _, r in runs.iterrows():
    t0, t1, n = r.t_start_epoch, r.t_end_epoch, r.n
    per = {v: energy(v, t0, t1) for v in logs}
    active = [c[4:] for c in mix_cols if r[c] > 0]
    e_act, e_all = sum(per[v] for v in active), sum(per.values())
    wall = t1 - t0
    rows.append({**r.to_dict(), "mode": "separate",
                 "energy_per_query_j": e_act / n, "energy_per_query_hosted_j": e_all / n,
                 "dyn_energy_per_query_j": (e_act - wall * sum(idle_w[v] for v in active)) / n,
                 "dyn_energy_per_query_hosted_j": (e_all - wall * sum(idle_w.values())) / n,
                 "idle_power_w": sum(idle_w[v] for v in active),
                 **{f"energy_{v}_j": per[v] for v in logs}})
res = pd.DataFrame(rows)
res.to_csv(out / "runs_separate.csv", index=False)
for f in Path(a.solo).glob("runs_solo_*.csv"):
    shutil.copy(f, out / f.name)
print(f"{len(res)} runs; idle power per GPU (W): " + ", ".join(f"{v}:{w:.1f}" for v, w in idle_w.items()))
print(res.groupby(["policy", "load"])[["energy_per_query_j", "energy_per_query_hosted_j"]].mean().round(2).to_string())
print("->", out / "runs_separate.csv")
