"""Few-shot repair of a router on an unseen task.

Leave one dataset D out. The 'shifted' router is trained on the other two
datasets. We then get k labeled examples from D (drawn from D's TRAIN split,
so the test prompts are untouched) and compare repairs:

  intercept : add one logit offset per variant, fit by maximum likelihood on
              the k examples (fixes base-rate miscalibration; keeps ranking)
  platt     : per-variant logistic recalibration (slope + offset) on the logit;
              falls back to the offset fit if the fitted slope is not positive
              (with few examples it can invert the ranking)
  retrain   : retrain the router on the other datasets + the k examples

Reference points: k = 0 (no repair) and the in-distribution router, trained
on all three datasets' full train splits. Metrics on D's test prompts:
calibration gap, Brier score and AUC per variant, plus accuracy and energy at
the threshold policy (tau = 0.5). Each k is repeated over several random draws.

    python scripts/fewshot_recal.py --config configs/router.yaml --variants fp16 int4 small
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import load_yaml  # noqa: E402
from carouter.diagnostics import fit_routers, routed_outcome  # noqa: E402
from carouter.embed import make_embedder  # noqa: E402
from carouter.labels import cost_order, load_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["fp16", "int4", "small"])
ap.add_argument("--config", default="configs/router.yaml")
ap.add_argument("--embedder", default="tfidf")
ap.add_argument("--cost-metric", default="energy_est_j")
ap.add_argument("--ks", type=int, nargs="*", default=[0, 10, 20, 50, 100, 200, 500])
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--out", default="results/router/fewshot_recal")
ap.add_argument("--no-tune", action="store_true")
a = ap.parse_args()
warnings.filterwarnings("ignore")

cfg = load_yaml(a.config); rc = cfg["router"]; seed = cfg["seed"]; metric = a.cost_metric
tune = rc.get("tune", True) and not a.no_tune
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
df = load_cache(cfg["paths"]["cache_dir"], a.variants, cfg["paths"]["subsets"])
order = cost_order(df, a.variants, metric)
texts = np.array(df[rc["embed_field"]].fillna("").tolist(), dtype=object)
tr, te = train_test_split(np.arange(len(df)), test_size=rc["test_size"], random_state=seed,
                          stratify=df["dataset"])
ds = df["dataset"].to_numpy()
Ycols = [f"correct_{v}" for v in order]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def sigm(z):
    return 1 / (1 + np.exp(-z))


def fit_offset(z, y, iters=50):
    """MLE logit offset b for p = sigm(z + b) (Newton's method, lightly regularized)."""
    b = 0.0
    for _ in range(iters):
        p = sigm(z + b)
        g = np.sum(p - y) + 0.1 * b; h = np.sum(p * (1 - p)) + 0.1
        b -= g / h
        if abs(g / h) < 1e-6:
            break
    return b


def train(idx):
    emb = make_embedder(a.embedder).fit(list(texts[idx]))
    r = fit_routers(emb.transform(list(texts[idx])), df.iloc[idx], order, "logreg", seed,
                    rc["none_policy"], tune)["correctness"]
    return emb, r


def score(Pc, dte, label, **kw):
    row = {**kw, "method": label}
    for j, v in enumerate(order):
        y = dte[f"correct_{v}"].to_numpy().astype(int)
        row[f"calib_gap_{v}"] = float(Pc[:, j].mean() - y.mean())
        row[f"brier_{v}"] = float(brier_score_loss(y, np.clip(Pc[:, j], 0, 1)))
        row[f"auc_{v}"] = float(roc_auc_score(y, Pc[:, j])) if 0 < y.mean() < 1 else None
    ok = Pc >= 0.5
    ch = np.array(order)[np.where(ok.any(1), ok.argmax(1), len(order) - 1)]
    o = routed_outcome(dte, ch, order, metric)
    row["acc_tau0.5"], row[f"cost_tau0.5"] = o["accuracy"], o[f"mean_{metric}"]
    for v in order:
        row[f"frac_{v}"] = o[f"frac_{v}"]
    return row


rows = []
for held in sorted(set(ds)):
    te_h = te[ds[te] == held]; dte = df.iloc[te_h]
    pool = tr[ds[tr] == held]                  # labeled examples for repair come from here
    base_tr = tr[ds[tr] != held]
    emb_in, r_in = train(tr)
    rows.append(score(r_in.p_correct(emb_in.transform(list(texts[te_h]))), dte, "in_dist",
                      held_out=held, k=None, rep=0))
    emb_s, r_s = train(base_tr)
    P_te = r_s.p_correct(emb_s.transform(list(texts[te_h])))
    rows.append(score(P_te, dte, "shifted", held_out=held, k=0, rep=0))
    rng = np.random.default_rng(seed)
    for k in [k for k in a.ks if k > 0]:
        for rep in range(a.repeats):
            ki = rng.choice(pool, size=min(k, len(pool)), replace=False)
            P_k = r_s.p_correct(emb_s.transform(list(texts[ki])))
            Yk = df.iloc[ki][Ycols].to_numpy().astype(int)
            # intercept
            Pi = np.stack([sigm(logit(P_te[:, j]) + fit_offset(logit(P_k[:, j]), Yk[:, j]))
                           for j in range(len(order))], 1)
            rows.append(score(Pi, dte, "intercept", held_out=held, k=k, rep=rep))
            # platt
            Pp = []
            for j in range(len(order)):
                y = Yk[:, j]
                m = (LogisticRegression(C=10.0).fit(logit(P_k[:, j])[:, None], y)
                     if 0 < y.mean() < 1 else None)
                if m is not None and m.coef_[0, 0] > 0:
                    Pp.append(m.predict_proba(logit(P_te[:, j])[:, None])[:, 1])
                else:  # single-class sample or inverted slope: fall back to the offset fit
                    Pp.append(sigm(logit(P_te[:, j]) + fit_offset(logit(P_k[:, j]), y)))
            rows.append(score(np.stack(Pp, 1), dte, "platt", held_out=held, k=k, rep=rep))
            # retrain with the k examples added
            emb_r, r_r = train(np.concatenate([base_tr, ki]))
            rows.append(score(r_r.p_correct(emb_r.transform(list(texts[te_h]))), dte, "retrain",
                              held_out=held, k=k, rep=rep))
        print(f"held-out {held}: k={k} done", flush=True)

res = pd.DataFrame(rows)
res.to_csv(out / "fewshot_recal_raw.csv", index=False)
num = [c for c in res if c.startswith(("calib_gap_", "brier_", "auc_", "acc_", "cost_", "frac_"))]
agg = res.groupby(["held_out", "method", "k"], dropna=False)[num].mean().reset_index()
agg["abs_calib_gap_mean"] = agg[[f"calib_gap_{v}" for v in order]].abs().mean(1)
agg.to_csv(out / "fewshot_recal_summary.csv", index=False)
pd.set_option("display.width", 250)
cols = ["held_out", "method", "k", "abs_calib_gap_mean"] + [f"auc_{v}" for v in order] + \
       ["acc_tau0.5", "cost_tau0.5"]
print(agg[cols].round(3).to_string(index=False))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, (held, g) in zip(axes, agg.groupby("held_out")):
    ref_in = g[g.method == "in_dist"].abs_calib_gap_mean.iloc[0]
    ref_0 = g[g.method == "shifted"].abs_calib_gap_mean.iloc[0]
    for m, st in [("intercept", "-o"), ("platt", "-s"), ("retrain", "-^")]:
        gm = g[g.method == m].sort_values("k")
        ax.plot(gm.k, gm.abs_calib_gap_mean, st, ms=4, label=m)
    ax.axhline(ref_in, color="k", ls=":", lw=1, label="in-distribution")
    ax.axhline(ref_0, color="gray", ls="--", lw=1, label="no repair (k=0)")
    ax.set_xscale("log"); ax.set_title(f"held out: {held}", fontsize=10)
    ax.set_xlabel("labeled examples from new task (k)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("mean |calibration gap|"); axes[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(out / "fewshot_recal.png", dpi=150); fig.savefig(out / "fewshot_recal.pdf")
print("results ->", out)
