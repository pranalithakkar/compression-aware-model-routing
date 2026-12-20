"""Confidence cascade: answer with `small` when it is confident, else escalate.

Uses cache/logprobs_small.jsonl (scripts/run_logprobs.py) for small's answer
and confidence, and the bs=1 cache for the escalation target's correctness and
energy. The cascade always pays for small, plus the target when it escalates.

Protocol: the logprob prompts (router test split) are split 50/50 by dataset.
Thresholds are chosen on the first half (cheapest within `tol` of always-fp16
accuracy) and reported on the second half. The full sweep on the second half
is exported for frontier plots.

    python scripts/logprob_cascade.py --cache cache
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache")
ap.add_argument("--logprobs", default=None, help="default: <cache>/logprobs_small.jsonl")
ap.add_argument("--cost-metric", default="energy_est_j")
ap.add_argument("--tol", type=float, default=0.01)
ap.add_argument("--out", default="results/router/logprob_cascade")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

lp = pd.DataFrame(read_jsonl(a.logprobs or Path(a.cache) / "logprobs_small.jsonl")).set_index("id")
V = ["small", "int4", "fp16"]
C = {v: pd.DataFrame(read_jsonl(Path(a.cache) / f"{v}.jsonl")).set_index("id").loc[lp.index] for v in V}
ds = lp["dataset"].to_numpy()
ok_small = lp["correct"].astype(bool).to_numpy()            # live re-scored answer
same_text = (lp["response_text"] == C["small"]["response_text"]).mean()
ok = {v: C[v]["correct"].astype(bool).to_numpy() for v in ["int4", "fp16"]}
cost = {v: C[v][a.cost_metric].to_numpy(float) for v in V}
FEATS = ["mean_lp", "min_lp", "tail_mean_lp", "tail_min_lp"]

report = {"n": len(lp), "small_text_identical_to_cache": float(same_text), "auc": {}}
for f in FEATS:
    x = lp[f].to_numpy(float)
    r = {"all": float(roc_auc_score(ok_small, x))}
    for d in sorted(set(ds)):
        m = ds == d
        if 0 < ok_small[m].mean() < 1:
            r[d] = float(roc_auc_score(ok_small[m], x[m]))
    report["auc"][f] = r
print("AUC of small's confidence for small being correct:")
print(pd.DataFrame(report["auc"]).T.round(3).to_string())
print(f"(small's text identical to the A100 cache on {100 * same_text:.1f}% of prompts)")

idx = np.arange(len(lp))
sel_i, rep_i = train_test_split(idx, test_size=0.5, random_state=a.seed, stratify=ds)


def thresholds(x, i, q, scope):
    """Thresholds at quantile q of small's confidence on rows i: one global
    threshold, or one per dataset (assumes the task is known at serving time)."""
    if scope == "global":
        t = np.quantile(x[i], q); return {d: t for d in sorted(set(ds))}
    return {d: np.quantile(x[i][ds[i] == d], q) for d in sorted(set(ds))}


def run(feat, target, q, i, scope):
    x = lp[feat].to_numpy(float)
    th = thresholds(x, sel_i, q, scope)                     # thresholds always come from the selection half
    accept = np.array([x[k] >= th[ds[k]] for k in i])
    acc = np.where(accept, ok_small[i], ok[target][i]).mean()
    en = (cost["small"][i] + np.where(accept, 0.0, cost[target][i])).mean()
    return {"feature": feat, "target": target, "scope": scope, "quantile": float(q),
            "accept_rate": float(accept.mean()), "accuracy": float(acc), f"mean_{a.cost_metric}": float(en)}


qs = np.linspace(0, 1, 51)
SCOPES = ["global", "per_dataset"]
sweep_sel = [run(f, t, q, sel_i, sc) for f in FEATS for t in ["int4", "fp16"] for sc in SCOPES for q in qs]
sweep_rep = [run(f, t, q, rep_i, sc) for f in FEATS for t in ["int4", "fp16"] for sc in SCOPES for q in qs]
pd.DataFrame(sweep_rep).to_csv(out / "cascade_sweep_reporthalf.csv", index=False)
ck = f"mean_{a.cost_metric}"
ref = {"always_fp16": (ok["fp16"][rep_i].mean(), cost["fp16"][rep_i].mean()),
       "always_int4": (ok["int4"][rep_i].mean(), cost["int4"][rep_i].mean()),
       "always_small": (ok_small[rep_i].mean(), cost["small"][rep_i].mean())}
target_acc_sel = ok["fp16"][sel_i].mean() - a.tol
chosen = []
for f in FEATS:
    for t in ["int4", "fp16"]:
        for sc in SCOPES:
            cand = [s for s in sweep_sel if s["feature"] == f and s["target"] == t and s["scope"] == sc
                    and s["accuracy"] >= target_acc_sel]
            if not cand:
                continue
            best = min(cand, key=lambda s: s[ck])
            chosen.append({**run(f, t, best["quantile"], rep_i, sc), "selected_on": "first half"})
report["reference_reporthalf"] = {k: {"accuracy": float(v[0]), ck: float(v[1])} for k, v in ref.items()}
report["selected"] = chosen
(out / "logprob_cascade.json").write_text(json.dumps(report, indent=1))
print("\nReport half (n=%d): references" % len(rep_i))
for k, (acc, en) in ref.items():
    print(f"  {k:13s} acc {acc:.3f}  {en:7.1f} J")
print(f"Cascades selected on the other half (within {a.tol} of fp16):")
print(pd.DataFrame(chosen).round(3).to_string(index=False) if chosen else "  none met the target")
print("->", out)
