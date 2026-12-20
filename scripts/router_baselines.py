"""Stronger router baselines under one protocol.

All routers are trained on the FIT split, their operating points are chosen on
VAL (cheapest within `tol` of always-fp16 val accuracy) and reported once on
TEST, so they are directly comparable. Routers:

  logreg   per-variant logistic regression (our router; CV-tuned C)
  mlp      per-variant MLP (CV-tuned width/alpha)
  knn      k-nearest-neighbour correctness averaging (RouterBench-style), k tuned
           on an inner hold-out of FIT
  mf       RouteLLM-style matrix factorisation: logit(x, v) = w . (e_v * W x) + b_v,
           trained jointly over variants with BCE (torch, CPU), early-stopped on an
           inner hold-out of FIT
  task     one fixed variant per dataset (all assignments), chosen on VAL
  <name>   external probabilities from --external name=path.csv
           (columns: id, p_<variant>; e.g. the BERT router from train_bert_router.py)

    python scripts/router_baselines.py --embedder tfidf --tag baselines__tfidf
    python scripts/router_baselines.py --tag baselines__minilm \
        --external bert=results/router/bert_router/probs.csv
Writes results/router/<tag>/selected.csv, auc.csv, probs_<router>.csv
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import load_yaml  # noqa: E402
from carouter.diagnostics import routed_outcome  # noqa: E402
from carouter.embed import make_embedder  # noqa: E402
from carouter.labels import cost_order, load_cache  # noqa: E402
from carouter.router import CorrectnessRouter, route_utility  # noqa: E402
from carouter.splits import router_splits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["fp16", "int4", "small"])
ap.add_argument("--config", default="configs/router.yaml")
ap.add_argument("--embedder")
ap.add_argument("--cost-metric", default="energy_est_j")
ap.add_argument("--routers", nargs="+", default=["logreg", "mlp", "knn", "mf"])
ap.add_argument("--external", nargs="*", default=[], help="name=path.csv")
ap.add_argument("--tolerances", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02])
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int)
a = ap.parse_args()
warnings.filterwarnings("ignore")

cfg = load_yaml(a.config); rc = cfg["router"]; seed = cfg["seed"] if a.seed is None else a.seed
emb_name = a.embedder or rc["embedder"]; metric = a.cost_metric; ck = f"mean_{metric}"
out = Path(cfg["paths"]["results_dir"]) / a.tag; out.mkdir(parents=True, exist_ok=True)
df = load_cache(cfg["paths"]["cache_dir"], a.variants, cfg["paths"]["subsets"])
order = cost_order(df, a.variants, metric); V = len(order)
sp = router_splits(df, rc["test_size"], rc.get("val_size", 0.2), seed)
texts = df[rc["embed_field"]].fillna("").tolist()
Y = np.stack([df[f"correct_{v}"].to_numpy().astype(int) for v in order], 1)
ds = df["dataset"].to_numpy()
fit, val, te = sp["fit"], sp["val"], sp["test"]
unit = np.array([df[f"{metric}_{v}"].iloc[fit].mean() for v in order])
print(f"{len(df)} prompts | order {order} | fit {len(fit)} val {len(val)} test {len(te)} | embedder {emb_name}")

t0 = time.time()
emb = make_embedder(emb_name).fit([texts[i] for i in fit])
X = emb.transform(texts).astype(np.float32)
Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
print(f"embedded in {time.time() - t0:.0f}s")

rng = np.random.default_rng(seed)
inner = rng.permutation(fit); n_in = int(0.1 * len(fit))
fit_in, hold = np.sort(inner[n_in:]), np.sort(inner[:n_in])   # for k / early stopping only


def p_logreg(kind):
    r = CorrectnessRouter(order, kind, seed, tune=True).fit(X[fit], {v: Y[fit, j] for j, v in enumerate(order)})
    return r.p_correct(X), {"params": r.params}


def p_knn():
    nn = NearestNeighbors(metric="cosine").fit(Xn[fit_in])
    best = None
    for k in [5, 10, 25, 50, 100, 200]:
        _, ind = nn.kneighbors(Xn[hold], n_neighbors=k)
        P = (Y[fit_in][ind].mean(1) * k + 0.5) / (k + 1)           # light smoothing
        ll = np.mean([log_loss(Y[hold, j], P[:, j], labels=[0, 1]) for j in range(V)])
        if best is None or ll < best[0]:
            best = (ll, k)
    k = best[1]
    nn = NearestNeighbors(metric="cosine").fit(Xn[fit])         # neighbour indices are positions in `fit`
    Yf = Y[fit]
    P = np.zeros((len(df), V))
    for s in np.array_split(np.arange(len(df)), 20):
        _, ind = nn.kneighbors(Xn[s], n_neighbors=k + 1)
        for r, q in enumerate(s):
            row = ind[r]
            if fit_mask[q]:                                     # a training prompt: drop itself
                row = row[row != pos_in_fit[q]]
            P[q] = (Yf[row[:k]].mean(0) * k + 0.5) / (k + 1)
    return P, {"k": k}


fit_mask = np.zeros(len(df), bool); fit_mask[fit] = True
pos_in_fit = {}  # filled below (index in df -> row in fit order) for kNN look-ups


def p_mf(dim=64, epochs=60, lr=1e-3, wd=1e-4, patience=6):
    import torch
    torch.manual_seed(seed)
    Xt = torch.tensor(X); Yt = torch.tensor(Y, dtype=torch.float32)
    W = torch.nn.Linear(X.shape[1], dim, bias=False)
    E = torch.nn.Embedding(V, dim); w = torch.nn.Linear(dim, 1, bias=False); b = torch.nn.Parameter(torch.zeros(V))
    params = list(W.parameters()) + list(E.parameters()) + list(w.parameters()) + [b]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    vid = torch.arange(V)

    def logits(ix):
        h = W(Xt[ix])                                          # (n, dim)
        return w(h[:, None, :] * E(vid)[None, :, :]).squeeze(-1) + b   # (n, V)

    lossf = torch.nn.BCEWithLogitsLoss()
    best, bad, state = 1e9, 0, None
    tr_idx = torch.tensor(fit_in); ho_idx = torch.tensor(hold)
    for ep in range(epochs):
        perm = tr_idx[torch.randperm(len(tr_idx))]
        for s in range(0, len(perm), 256):
            ix = perm[s:s + 256]
            opt.zero_grad(); l = lossf(logits(ix), Yt[ix]); l.backward(); opt.step()
        with torch.no_grad():
            hl = lossf(logits(ho_idx), Yt[ho_idx]).item()
        if hl < best - 1e-4:
            best, bad, state = hl, 0, [p.detach().clone() for p in params]
        else:
            bad += 1
            if bad >= patience:
                break
    with torch.no_grad():
        for p, s in zip(params, state):
            p.copy_(s)
        P = torch.sigmoid(logits(torch.arange(len(df)))).numpy()
    return P, {"epochs": ep + 1, "holdout_bce": best}


def p_external(path):
    e = pd.read_csv(path).set_index("id")
    P = np.full((len(df), V), np.nan)
    common = df.index.intersection(e.index)
    rows = df.index.get_indexer(common)
    for j, v in enumerate(order):
        P[rows, j] = e.loc[common, f"p_{v}"].to_numpy()
    missing = np.isnan(P[np.concatenate([val, te])]).any(1).sum()
    if missing:
        raise SystemExit(f"{path}: {missing} val/test prompts have no probabilities")
    return P, {"source": str(path)}


for k_, i in enumerate(fit):
    pos_in_fit[i] = k_

probs, info = {}, {}
for r in a.routers:
    t0 = time.time()
    probs[r], info[r] = {"logreg": lambda: p_logreg("logreg"), "mlp": lambda: p_logreg("mlp"),
                         "knn": p_knn, "mf": p_mf}[r]()
    info[r]["seconds"] = round(time.time() - t0, 1)
    print(f"  {r}: {info[r]}")
for spec in a.external:
    name, path = spec.split("=", 1)
    probs[name], info[name] = p_external(path)

# ---- selection on val, report on test ----
taus = np.linspace(0, 1, 41)
lams = np.concatenate([[0.0], np.geomspace(1e-3, 5, 60)])
dval, dte = df.iloc[val], df.iloc[te]
ref_val = Y[val, order.index("fp16")].mean(); ref_te = Y[te, order.index("fp16")].mean()
fp16_cost_te = dte[f"{metric}_fp16"].mean()


def choose(P, policy, knob):
    if policy == "threshold":
        ok = P >= knob
        return np.array(order)[np.where(ok.any(1), ok.argmax(1), V - 1)]
    return route_utility(order, P, dict(zip(order, unit)), knob)


rows = []
for name, P in probs.items():
    for policy, grid in [("threshold", taus), ("utility", lams)]:
        vpts = [(k, routed_outcome(dval, choose(P[val], policy, k), order, metric)) for k in grid]
        for tol in a.tolerances:
            ok = [(k, o) for k, o in vpts if o["accuracy"] >= ref_val - tol - 1e-12]
            k, o = min(ok, key=lambda t: t[1][ck]) if ok else max(vpts, key=lambda t: t[1]["accuracy"])
            t = routed_outcome(dte, choose(P[te], policy, k), order, metric)
            rows.append({"router": name, "policy": policy, "tol": tol, "knob": float(k), "val_met": bool(ok),
                         "test_acc": t["accuracy"], f"test_{metric}": t[ck],
                         "saving_vs_fp16": 1 - t[ck] / fp16_cost_te,
                         **{f"frac_{v}": t[f"frac_{v}"] for v in order}})

# task-level rule (one variant per dataset) chosen on val
names = sorted(set(ds))
combos = list(itertools.product(order, repeat=len(names)))
def task_choice(idx, combo):
    m = dict(zip(names, combo)); return np.array([m[x] for x in ds[idx]])
vt = [(c, routed_outcome(dval, task_choice(val, c), order, metric)) for c in combos]
for tol in a.tolerances:
    ok = [(c, o) for c, o in vt if o["accuracy"] >= ref_val - tol - 1e-12]
    c, o = min(ok, key=lambda t: t[1][ck]) if ok else max(vt, key=lambda t: t[1]["accuracy"])
    t = routed_outcome(dte, task_choice(te, c), order, metric)
    rows.append({"router": "task_rule", "policy": "|".join(f"{n}={v}" for n, v in zip(names, c)), "tol": tol,
                 "knob": np.nan, "val_met": bool(ok), "test_acc": t["accuracy"], f"test_{metric}": t[ck],
                 "saving_vs_fp16": 1 - t[ck] / fp16_cost_te, **{f"frac_{v}": t[f"frac_{v}"] for v in order}})
for v in order:
    t = routed_outcome(dte, np.array([v] * len(te)), order, metric)
    rows.append({"router": f"always_{v}", "policy": "-", "tol": np.nan, "knob": np.nan, "val_met": True,
                 "test_acc": t["accuracy"], f"test_{metric}": t[ck], "saving_vs_fp16": 1 - t[ck] / fp16_cost_te,
                 **{f"frac_{w}": float(v == w) for w in order}})
sel = pd.DataFrame(rows)
sel.to_csv(out / "selected.csv", index=False)

# ---- ranking quality on test ----
auc_rows = []
for name, P in probs.items():
    r = {"router": name}
    for j, v in enumerate(order):
        y, p = Y[te, j], P[te, j]
        r[f"auc_{v}"] = roc_auc_score(y, p)
        within = [roc_auc_score(y[ds[te] == d], p[ds[te] == d]) for d in names if 0 < y[ds[te] == d].mean() < 1]
        r[f"auc_within_mean_{v}"] = float(np.mean(within))
        r[f"brier_{v}"] = float(np.mean((p - y) ** 2))
    auc_rows.append(r)
auc = pd.DataFrame(auc_rows); auc.to_csv(out / "auc.csv", index=False)
for name, P in probs.items():
    pd.DataFrame({"id": df.index[np.concatenate([val, te])],
                  "split": ["val"] * len(val) + ["test"] * len(te),
                  **{f"p_{v}": P[np.concatenate([val, te]), j] for j, v in enumerate(order)}}).to_csv(
        out / f"probs_{name}.csv", index=False)
(out / "info.json").write_text(json.dumps({"embedder": emb_name, "order": order, "seed": seed,
                                           "routers": info, "test_fp16_acc": ref_te}, indent=1, default=str))

pd.set_option("display.width", 220)
print("\nRanking quality on test (AUC overall | mean within-dataset AUC):")
print(auc[["router"] + [c for c in auc if c.startswith("auc")]].round(3).to_string(index=False))
print(f"\nSelected on val, reported on test (always-fp16 test acc {ref_te:.3f}, {fp16_cost_te:.1f} J):")
show = sel[sel.tol.isin([0.0, 0.01]) | sel.router.str.startswith("always")]
print(show[["router", "policy", "tol", "test_acc", f"test_{metric}", "saving_vs_fp16"]].round(3).to_string(index=False))
print("->", out)
