"""Router-side diagnostics.

Covers what the router owner needs to train, tune and stress-test routers:
classifier quality, the outcome of a routing decision (used to choose
operating points), and per-query router overhead. Baselines, Pareto analysis
and final plots belong to the evaluation component, which consumes
`predictions.csv` / `operating_points.csv` written by scripts/train_router.py.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .router import CheapestLabelRouter, CorrectnessRouter, route_utility


def classifier_quality(router, X, df, labels=None):
    """Per-variant AUC / Brier for P(correct); label accuracy for the
    cheapest-label router."""
    out = {}
    Pc = router.p_correct(X)
    for j, v in enumerate(router.order):
        y = df[f"correct_{v}"].to_numpy().astype(int)
        p = np.clip(Pc[:, j], 0, 1)
        informative = 0 < y.mean() < 1 and np.ptp(p) > 1e-6   # constant p -> AUC undefined
        out[f"auc_{v}"] = float(roc_auc_score(y, p)) if informative else None
        out[f"brier_{v}"] = float(brier_score_loss(y, p))
        out[f"base_rate_{v}"] = float(y.mean())
        if "dataset" in df:
            # Overall AUC mostly reflects which task a prompt is from. These two
            # separate that from per-prompt difficulty:
            #   auc_within_<ds>_<v>: AUC inside one dataset (difficulty signal)
            #   auc_dataset_only_<v>: a predictor that only knows the dataset's base rate
            d = df["dataset"].to_numpy()
            base = pd.Series(y).groupby(d).transform("mean").to_numpy()
            out[f"auc_dataset_only_{v}"] = (float(roc_auc_score(y, base))
                                            if 0 < y.mean() < 1 and np.ptp(base) > 0 else None)
            if np.ptp(p) > 1e-6:
                for ds in np.unique(d):
                    m = d == ds
                    if 0 < y[m].mean() < 1:
                        out[f"auc_within_{ds}_{v}"] = float(roc_auc_score(y[m], p[m]))
    if isinstance(router, CheapestLabelRouter) and labels is not None:
        out["label_acc"] = float((router.route(X) == np.asarray(labels)).mean())
        out["label_majority_acc"] = float(labels.value_counts(normalize=True).iloc[0])
    return out


def routed_outcome(df, choice, order, cost_metric="energy_j", overhead=None):
    """Accuracy and mean cost if each prompt is answered by `choice[i]`.
    Router overhead (latency_s / energy_j per query) is added to the cost."""
    choice = np.asarray(choice)
    idx = np.array([order.index(c) for c in choice])
    r = np.arange(len(df))
    C = np.stack([df[f"correct_{v}"].to_numpy() for v in order], 1)[r, idx]
    M = df[[f"{cost_metric}_{v}" for v in order]].to_numpy(float)[r, idx]
    ov = overhead or {}
    M = M + (ov.get("energy_j", 0.0) if "energy" in cost_metric else ov.get("latency_s", 0.0))
    out = {"accuracy": float(C.mean()), f"mean_{cost_metric}": float(np.nanmean(M))}
    for v in order:
        out[f"frac_{v}"] = float((choice == v).mean())
    return out


def operating_points(router, X, df, costs, cost_metric="energy_j", n=41, overhead=None):
    """Threshold (tau) and utility (lambda) sweeps for one router."""
    pts = []
    P = router.proba(X)
    for t in np.linspace(0, 1, n):
        pts.append({"policy": "threshold", "knob": float(t),
                    **routed_outcome(df, router.route(X, tau=t, P=P), router.order,
                                     cost_metric, overhead)})
    Pc = router.p_correct(X)
    for lam in np.concatenate([[0.0], np.geomspace(1e-3, 5, n - 1)]):
        pts.append({"policy": "utility", "knob": float(lam),
                    **routed_outcome(df, route_utility(router.order, Pc, costs, lam),
                                     router.order, cost_metric, overhead)})
    return pts


def measure_overhead(embedder, router, texts, n=200, power_w=None, tau=0.5):
    """Per-query router overhead at bs=1: embed + classify (wall clock).
    Energy is estimated as latency x power_w if a power figure is supplied."""
    texts = list(texts)[:n]
    for t in texts[:5]:
        router.route(embedder.transform([t]), tau=tau)
    te, tc = [], []
    for t in texts:
        t0 = time.perf_counter(); X = embedder.transform([t]); t1 = time.perf_counter()
        router.route(X, tau=tau); t2 = time.perf_counter()
        te.append(t1 - t0); tc.append(t2 - t1)
    lat = float(np.mean(te) + np.mean(tc))
    return {"embed_ms": 1e3 * float(np.mean(te)), "classify_ms": 1e3 * float(np.mean(tc)),
            "total_ms": 1e3 * lat, "p95_ms": 1e3 * float(np.percentile(np.add(te, tc), 95)),
            "latency_s": lat, "energy_j": lat * power_w if power_w else 0.0, "n": len(texts)}


def fit_routers(X, df_train, order, kind="logreg", seed=0, none_policy="most_expensive",
                tune=False):
    from .labels import cheapest_correct
    cr = CorrectnessRouter(order, kind, seed, tune).fit(
        X, {v: df_train[f"correct_{v}"].to_numpy() for v in order})
    labels, _ = cheapest_correct(df_train, order, none_policy)
    lr = CheapestLabelRouter(order, kind, seed, tune).fit(X, labels)
    return {"correctness": cr, "cheapest_label": lr}


def apply_knob(router, X, policy, knob, costs):
    if policy == "threshold":
        return router.route(X, tau=knob)
    return route_utility(router.order, router.p_correct(X), costs, knob)


def select_point(points, ref_acc, tol, cost_key):
    """Cheapest operating point whose accuracy is within `tol` of `ref_acc`
    (normally always-most-expensive on the SAME split). Falls back to the most
    accurate point if none qualifies. Use on validation data only."""
    ok = [p for p in points if p["accuracy"] >= ref_acc - tol - 1e-12]
    if ok:
        return min(ok, key=lambda p: (p[cost_key], -p["accuracy"])), True
    return max(points, key=lambda p: (p["accuracy"], -p[cost_key])), False
