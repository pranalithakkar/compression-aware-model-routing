"""Train routers from the cache and export predictions for evaluation.

    python scripts/train_router.py --variants fp16 int4            # MVP
    python scripts/train_router.py --variants fp16 int4 small

Protocol (no test-set peeking):
  1. Stratified train/test split (by dataset).
  2. Train is split again into fit/val. Routers (with CV hyperparameter tuning
     on the fit part) are swept on val, and for each router x policy x
     tolerance the cheapest knob within `tol` of always-most-expensive val
     accuracy is selected.
  3. Embedder and routers are refit on the full train split, and the selected
     knobs are applied ONCE to test -> summary.json["selected"].
  The full test sweep is still exported for Pareto plots.

Writes results/<tag>/:
  label_stats.csv          cheapest-correct label counts per dataset
  predictions.csv          per test prompt: label + P(correct) per variant per router
  operating_points.csv     test accuracy / cost / mix along tau and lambda sweeps
  val_operating_points.csv the same on the validation split (used for selection)
  summary.json             cost order, hyperparameters, classifier quality, overhead,
                           selected operating points (val-chosen, test-reported)
  routers.pkl              fitted routers (+ embedder if picklable)
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import load_yaml  # noqa: E402
from carouter.diagnostics import (apply_knob, classifier_quality, fit_routers,  # noqa: E402
                                  measure_overhead, operating_points, routed_outcome,
                                  select_point)
from carouter.embed import make_embedder  # noqa: E402
from carouter.labels import (cheapest_correct, cost_order, label_stats,  # noqa: E402
                             load_cache, load_meta)

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["fp16", "int4"])
ap.add_argument("--config", default="configs/router.yaml")
ap.add_argument("--embedder"); ap.add_argument("--classifier", choices=["logreg", "mlp"])
ap.add_argument("--cost-metric"); ap.add_argument("--tag")
ap.add_argument("--no-tune", action="store_true", help="skip CV hyperparameter search")
a = ap.parse_args()

cfg = load_yaml(a.config); rc = cfg["router"]; seed = cfg["seed"]
emb_name = a.embedder or rc["embedder"]; kind = a.classifier or rc["classifier"]
metric = a.cost_metric or rc["cost_metric"]
tune = rc.get("tune", True) and not a.no_tune
tols = rc.get("tolerances", [0.0, 0.01, 0.02])
cost_key = f"mean_{metric}"
tag = a.tag or "_".join(a.variants) + f"__{emb_name.split('/')[-1]}_{kind}"
out = Path(cfg["paths"]["results_dir"]) / tag; out.mkdir(parents=True, exist_ok=True)

df = load_cache(cfg["paths"]["cache_dir"], a.variants, cfg["paths"]["subsets"])
meta = load_meta(cfg["paths"]["cache_dir"], a.variants)
order = cost_order(df, a.variants, metric)
print(f"{len(df)} prompts | measured cost order ({metric}): {' < '.join(order)}")
ls = label_stats(df, order); ls.to_csv(out / "label_stats.csv"); print(ls)

texts = df[rc["embed_field"]].fillna("").tolist()
idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=rc["test_size"], random_state=seed,
                          stratify=df["dataset"])
fit_i, val_i = train_test_split(tr, test_size=rc.get("val_size", 0.2), random_state=seed,
                                stratify=df["dataset"].iloc[tr])
power = np.nanmean([meta[v].get("idle_power_w") or np.nan for v in order])
power = None if np.isnan(power) else power


def stage(train_i, eval_i):
    emb = make_embedder(emb_name).fit([texts[i] for i in train_i])
    Xa = emb.transform([texts[i] for i in train_i]); Xb = emb.transform([texts[i] for i in eval_i])
    da, db = df.iloc[train_i], df.iloc[eval_i]
    routers = fit_routers(Xa, da, order, kind, seed, rc["none_policy"], tune)
    costs = {v: da[f"{metric}_{v}"].mean() for v in order}
    return emb, routers, costs, Xb, db


def reference(d):
    return {f"always_{v}": routed_outcome(d, [v] * len(d), order, metric) for v in order}


# ---- 2. selection on validation ----
emb_v, routers_v, costs_v, Xval, dval = stage(fit_i, val_i)
ref_val = reference(dval)
val_pts, choices = [], {}
for name, r in routers_v.items():
    pts = operating_points(r, Xval, dval, costs_v, metric, rc["n_points"])
    val_pts += [{"router": name, **p} for p in pts]
    for pol in ("threshold", "utility"):
        for tol in tols:
            p, met = select_point([q for q in pts if q["policy"] == pol],
                                  ref_val[f"always_{order[-1]}"]["accuracy"], tol, cost_key)
            choices[(name, pol, tol)] = {"knob": p["knob"], "val": p, "val_target_met": met}
pd.DataFrame(val_pts).to_csv(out / "val_operating_points.csv", index=False)

# ---- 3. refit on full train, report on test ----
emb, routers, costs, Xte, dte = stage(tr, te)
te_labels, _ = cheapest_correct(dte, order, rc["none_policy"])
summary = {"variants_cost_order": order, "cost_metric": metric, "train_costs": costs,
           "embedder": emb_name, "classifier": kind, "tuned": tune,
           "n_fit": len(fit_i), "n_val": len(val_i), "n_train": len(tr), "n_test": len(te),
           "hyperparams": {}, "quality": {}, "overhead": {},
           "reference_test": reference(dte), "reference_val": ref_val, "selected": []}
pred = pd.DataFrame({"id": dte.index, "dataset": dte["dataset"].values, "label": te_labels.values})
pts = []
for name, r in routers.items():
    summary["hyperparams"][name] = r.params
    summary["quality"][name] = classifier_quality(r, Xte, dte, te_labels)
    ov = measure_overhead(emb, r, [texts[i] for i in te], rc["overhead_queries"], power)
    summary["overhead"][name] = ov
    Pc = r.p_correct(Xte)
    for j, v in enumerate(order):
        pred[f"p_{name}_{v}"] = Pc[:, j]
    pts += [{"router": name, **p} for p in operating_points(r, Xte, dte, costs, metric,
                                                             rc["n_points"], ov)]
    for (rn, pol, tol), c in choices.items():
        if rn != name:
            continue
        test = routed_outcome(dte, apply_knob(r, Xte, pol, c["knob"], costs), order, metric, ov)
        summary["selected"].append({"router": name, "policy": pol, "tolerance": tol,
                                    "knob": c["knob"], "val_target_met": c["val_target_met"],
                                    "val": c["val"], "test": test})

pred.to_csv(out / "predictions.csv", index=False)
pd.DataFrame(pts).to_csv(out / "operating_points.csv", index=False)
(out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
try:
    blob = {"routers": routers, "order": order, "costs": costs, "embedder_name": emb_name,
            "embedder": emb if emb_name == "tfidf" else None,
            "selected_knobs": {f"{k[0]}|{k[1]}|{k[2]}": v["knob"] for k, v in choices.items()}}
    (out / "routers.pkl").write_bytes(pickle.dumps(blob))
except Exception as e:  # noqa: BLE001
    print("could not pickle routers:", e)

# ---- console report ----
top, cheap = f"always_{order[-1]}", f"always_{order[0]}"
rt = summary["reference_test"]
print(f"\nTEST reference: {top} acc={rt[top]['accuracy']:.3f} {cost_key}={rt[top][cost_key]:.3f} | "
      f"{cheap} acc={rt[cheap]['accuracy']:.3f} {cost_key}={rt[cheap][cost_key]:.3f}")
print("hyperparams:", json.dumps(summary["hyperparams"], default=str))
rows = [{"router": s["router"], "policy": s["policy"], "tol": s["tolerance"], "knob": round(s["knob"], 4),
         "val_met": s["val_target_met"], "test_acc": round(s["test"]["accuracy"], 3),
         f"test_{metric}": round(s["test"][cost_key], 3),
         "saving_vs_top": f"{1 - s['test'][cost_key] / rt[top][cost_key]:+.1%}"}
        for s in summary["selected"]]
print(pd.DataFrame(rows).to_string(index=False))
print("results ->", out)
