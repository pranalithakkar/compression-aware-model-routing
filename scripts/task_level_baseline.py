"""Router ablation: route by task only (one fixed variant per dataset).

Enumerates every dataset -> variant assignment and reports the accuracy/cost
Pareto front on the router's test split (read from predictions.csv). The front
is computed on test, which is optimistic for this baseline, so a learned
router that beats it is beating a generous comparison.

    python scripts/task_level_baseline.py results/router/three__tfidf__none_fp16 \
        --cache cache --cost-metric energy_est_j
Writes <results dir>/task_level_front.json and prints the front plus the gap to
the router's selected operating points.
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

ap = argparse.ArgumentParser()
ap.add_argument("results_dir")
ap.add_argument("--cache", default="cache")
ap.add_argument("--cost-metric", default="energy_est_j")
a = ap.parse_args()

res = Path(a.results_dir)
summ = json.loads((res / "summary.json").read_text())
order, ck = summ["variants_cost_order"], a.cost_metric
pred = pd.read_csv(res / "predictions.csv").set_index("id")
C, K = {}, {}
for v in order:
    d = pd.DataFrame(read_jsonl(Path(a.cache) / f"{v}.jsonl")).set_index("id").loc[pred.index]
    C[v], K[v] = d["correct"].astype(bool).to_numpy(), d[ck].to_numpy(float)
ds = pred["dataset"].to_numpy(); names = sorted(set(ds))

pts = []
for combo in itertools.product(order, repeat=len(names)):
    m = dict(zip(names, combo))
    ch = np.array([m[x] for x in ds])
    acc = float(np.mean([C[v][i] for i, v in enumerate(ch)]))
    cost = float(np.mean([K[v][i] for i, v in enumerate(ch)]))
    pts.append({"accuracy": acc, f"mean_{ck}": cost, **m})
pts.sort(key=lambda p: p[f"mean_{ck}"])
front, best = [], -1.0
for p in pts:
    if p["accuracy"] > best + 1e-12:
        front.append(p); best = p["accuracy"]
(res / "task_level_front.json").write_text(json.dumps(front, indent=1))

print("Task-level routing front (test split):")
for p in front:
    print(f"  acc {p['accuracy']:.3f}  {p[f'mean_{ck}']:7.1f}  " + " ".join(f"{n}={p[n]}" for n in names))


def best_at(x):
    return max((p["accuracy"] for p in pts if p[f"mean_{ck}"] <= x + 1e-9), default=float("nan"))


print("\nRouter selected points vs best task-level accuracy at the same or lower cost:")
for s in summ["selected"]:
    t = s["test"]; c = t[f"mean_{ck}"]
    print(f"  {s['router']:14s} {s['policy']:9s} tol {s['tolerance']:.2f}: acc {t['accuracy']:.3f} @ {c:7.1f}"
          f" | task-level {best_at(c):.3f} | gain {100 * (t['accuracy'] - best_at(c)):+.2f} pts")
