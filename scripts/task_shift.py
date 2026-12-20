"""Task-shift robustness: leave-one-dataset-out vs in-distribution.

For each dataset D, both routers are evaluated on the SAME prompts (D's part of
the stratified test split):
  in_dist : trained on the train split of all datasets
  shifted : trained on the train split of all datasets except D
Differences isolate the effect of never having seen task D.

    python scripts/task_shift.py --variants fp16 int4 small

Writes results/<tag>/task_shift.csv with, per (held-out D, condition, router):
per-variant AUC and calibration gap (mean predicted P(correct) - actual rate),
label accuracy, and accuracy / cost / routing mix at fixed operating points.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import load_yaml  # noqa: E402
from carouter.diagnostics import classifier_quality, fit_routers, routed_outcome  # noqa: E402
from carouter.embed import make_embedder  # noqa: E402
from carouter.labels import cheapest_correct, cost_order, load_cache  # noqa: E402
from carouter.router import route_utility  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["fp16", "int4"])
ap.add_argument("--config", default="configs/router.yaml")
ap.add_argument("--embedder"); ap.add_argument("--classifier", choices=["logreg", "mlp"])
ap.add_argument("--cost-metric"); ap.add_argument("--tag")
ap.add_argument("--lambdas", type=float, nargs="*", default=[0.05, 0.1, 0.2, 0.5])
a = ap.parse_args()

cfg = load_yaml(a.config); rc = cfg["router"]; seed = cfg["seed"]
emb_name = a.embedder or rc["embedder"]; kind = a.classifier or rc["classifier"]
metric = a.cost_metric or rc["cost_metric"]
tag = a.tag or "_".join(a.variants) + f"__{emb_name.split('/')[-1]}_{kind}"
out = Path(cfg["paths"]["results_dir"]) / tag; out.mkdir(parents=True, exist_ok=True)

df = load_cache(cfg["paths"]["cache_dir"], a.variants, cfg["paths"]["subsets"])
order = cost_order(df, a.variants, metric)
texts = np.array(df[rc["embed_field"]].fillna("").tolist(), dtype=object)
tr, te = train_test_split(np.arange(len(df)), test_size=rc["test_size"], random_state=seed,
                          stratify=df["dataset"])
ds = df["dataset"].to_numpy()

rows = []
for held in sorted(set(ds)):
    te_h = te[ds[te] == held]
    dte = df.iloc[te_h]
    te_labels, _ = cheapest_correct(dte, order, rc["none_policy"])
    for cond, tr_idx in [("in_dist", tr), ("shifted", tr[ds[tr] != held])]:
        emb = make_embedder(emb_name).fit(list(texts[tr_idx]))
        Xtr, Xte = emb.transform(list(texts[tr_idx])), emb.transform(list(texts[te_h]))
        dtr = df.iloc[tr_idx]
        costs = {v: dtr[f"{metric}_{v}"].mean() for v in order}
        for name, r in fit_routers(Xtr, dtr, order, kind, seed, rc["none_policy"],
                                         rc.get("tune", True)).items():
            q = classifier_quality(r, Xte, dte, te_labels)
            Pc = r.p_correct(Xte)
            for j, v in enumerate(order):
                # undefined when the router assigns a constant (e.g. cheapest-label's
                # most expensive variant, whose cumulative probability is always 1)
                q[f"calib_gap_{v}"] = (float(Pc[:, j].mean() - dte[f"correct_{v}"].mean())
                                       if np.ptp(Pc[:, j]) > 1e-6 else None)
            row = {"held_out": held, "condition": cond, "router": name,
                   "n_train": len(tr_idx), "n_test": len(te_h), **q}
            for k, val in routed_outcome(dte, r.route(Xte, tau=0.5), order, metric).items():
                row[f"tau0.5_{k}"] = val
            for lam in a.lambdas:
                for k, val in routed_outcome(dte, route_utility(order, Pc, costs, lam),
                                             order, metric).items():
                    row[f"lam{lam}_{k}"] = val
            rows.append(row)
    print(f"held-out {held}: done")

res = pd.DataFrame(rows)
res.to_csv(out / "task_shift.csv", index=False)
show = ["held_out", "condition", "router"] + [c for c in res if c.startswith("auc_")] + \
       [c for c in res if c.startswith("calib_gap_")] + ["tau0.5_accuracy", f"tau0.5_mean_{metric}"]
pd.set_option("display.width", 200)
print(res[show].round(3).to_string(index=False))
print("results ->", out / "task_shift.csv")
