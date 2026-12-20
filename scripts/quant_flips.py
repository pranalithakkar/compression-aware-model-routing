"""Where does compression hurt, and can a router see it coming?

For each pair (compressed variant c, reference fp16):
  * contingency: both right / both wrong / only fp16 right ("harmful flip") /
    only c right ("helpful flip"), overall and per dataset
  * nesting: P(fp16 right | c right). Near 1 means c's successes are a subset
    of fp16's, leaving little for a router to exploit beyond "use c"
  * routing headroom decomposition: oracle gain of the pair = harmful-flip
    rate (accuracy recovered by escalating) + helpful-flip rate (accuracy
    gained by NOT escalating)
  * predictability: 5-fold CV AUC of predicting a harmful flip from the prompt
    alone (TF-IDF + logistic regression), within each dataset, among prompts
    fp16 answers correctly
  * mechanism: harmful-flip rate by fp16 output-length quartile (do
    compression errors compound over long generations?)
  * agreement signal: accuracy of the cheaper answer when small and int4
    agree vs disagree (a confidence signal for a cascade)

All outputs are from greedy decoding; repeated runs of the same variant gave
identical text (fp16 audit, 200 MMLU prompts x 3), so flips are not sampling noise.

    python scripts/quant_flips.py --cache cache --subsets data/subsets.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache")
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--out", default="results/router/quant_flips")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

V = ["fp16", "int4", "small"]
sub = pd.DataFrame(read_jsonl(a.subsets)).set_index("id")
D = {v: pd.DataFrame(read_jsonl(Path(a.cache) / f"{v}.jsonl")).set_index("id").loc[sub.index] for v in V}
ok = {v: D[v]["correct"].astype(bool).to_numpy() for v in V}
ds = sub["dataset"].to_numpy(); text = sub["prompt"].fillna("").to_numpy()
report = {"pairs": {}, "predictability": {}, "length": {}, "agreement": {}}


def table(mask_ref, mask_c, idx):
    r, c = mask_ref[idx], mask_c[idx]
    return {"n": int(idx.sum()), "both_right": float((r & c).mean()), "both_wrong": float((~r & ~c).mean()),
            "harmful_flip": float((r & ~c).mean()), "helpful_flip": float((~r & c).mean()),
            "acc_ref": float(r.mean()), "acc_c": float(c.mean()),
            "nesting_P_ref_given_c": float((r & c).sum() / max(c.sum(), 1)),
            "pair_oracle_acc": float((r | c).mean())}


for c in ["int4", "small"]:
    rows = {"all": table(ok["fp16"], ok[c], np.ones(len(ds), bool))}
    for d in sorted(set(ds)):
        rows[d] = table(ok["fp16"], ok[c], ds == d)
    report["pairs"][f"fp16_vs_{c}"] = rows

# Predictability of harmful flips from the prompt (within dataset, among fp16-correct)
for c in ["int4", "small"]:
    res = {}
    for d in sorted(set(ds)):
        m = (ds == d) & ok["fp16"]
        y = (~ok[c][m]).astype(int)
        if y.sum() < 10:
            res[d] = {"n": int(m.sum()), "positives": int(y.sum()), "auc": None}; continue
        clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                            LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
        cv = StratifiedKFold(5, shuffle=True, random_state=a.seed)
        p = cross_val_predict(clf, text[m], y, cv=cv, method="predict_proba")[:, 1]
        plen = D["fp16"]["prompt_tokens"].to_numpy(float)[m]
        res[d] = {"n": int(m.sum()), "positives": int(y.sum()), "flip_rate": float(y.mean()),
                  "auc_tfidf": float(roc_auc_score(y, p)),
                  "auc_prompt_length": float(roc_auc_score(y, plen))}
    report["predictability"][f"harmful_flip_{c}"] = res

# Mechanism: harmful flips vs fp16 generation length (quartiles within dataset)
for c in ["int4", "small"]:
    res = {}
    for d in sorted(set(ds)):
        m = (ds == d) & ok["fp16"]
        L = D["fp16"]["output_tokens"].to_numpy(float)[m]
        flip = ~ok[c][m]
        q = np.asarray(pd.qcut(pd.Series(L).rank(method="first"), 4, labels=False))
        res[d] = {f"Q{int(k) + 1}": {"median_tokens": float(np.median(L[q == k])),
                                     "flip_rate": float(flip[q == k].mean())}
                  for k in np.unique(q[~np.isnan(q)])}
    report["length"][f"harmful_flip_{c}"] = res

# Agreement between small and int4 extracted answers as a confidence signal
ea = {v: D[v]["extracted_answer"].astype(str).str.strip().str.lower().to_numpy() for v in V}
valid = (D["small"]["parse_status"].astype(str).to_numpy() == "parsed") & \
        (D["int4"]["parse_status"].astype(str).to_numpy() == "parsed")
for d in ["all"] + sorted(set(ds)):
    m = valid & ((ds == d) if d != "all" else True)
    agree = m & (ea["small"] == ea["int4"]); dis = m & (ea["small"] != ea["int4"])
    report["agreement"][d] = {
        "n_parsed": int(m.sum()), "agree_rate": float(agree.sum() / max(m.sum(), 1)),
        "acc_small_when_agree": float(ok["small"][agree].mean()) if agree.any() else None,
        "acc_small_when_disagree": float(ok["small"][dis].mean()) if dis.any() else None,
        "acc_fp16_when_disagree": float(ok["fp16"][dis].mean()) if dis.any() else None,
    }

(out / "quant_flips.json").write_text(json.dumps(report, indent=1))

# ---- print ----
for k, rows in report["pairs"].items():
    print(f"\n{k}")
    print(pd.DataFrame(rows).T[["n", "acc_ref", "acc_c", "harmful_flip", "helpful_flip", "nesting_P_ref_given_c",
                                "pair_oracle_acc"]].round(3).to_string())
for k, res in report["predictability"].items():
    print(f"\n{k}: predictability from prompt (5-fold CV, within dataset, fp16-correct prompts)")
    print(pd.DataFrame(res).T.round(3).to_string())
for k, res in report["length"].items():
    print(f"\n{k} by fp16 output-length quartile")
    for d, qs in res.items():
        print(f"  {d:6s} " + "  ".join(f"{q}: {v['flip_rate']:.3f} (~{v['median_tokens']:.0f} tok)" for q, v in qs.items()))
print("\nsmall/int4 answer agreement")
print(pd.DataFrame(report["agreement"]).T.round(3).to_string())
print("results ->", out)

# ---- figure: harmful-flip rate vs generation length (GSM8K) ----
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(4.8, 3.4))
for c, mk in [("int4", "s"), ("small", "o")]:
    qs = report["length"][f"harmful_flip_{c}"]["gsm8k"]
    xs = [qs[q]["median_tokens"] for q in sorted(qs)]; ys = [100 * qs[q]["flip_rate"] for q in sorted(qs)]
    ax.plot(xs, ys, marker=mk, label=f"{c} wrong, fp16 right")
ax.set_xlabel("FP16 answer length (median tokens per quartile)")
ax.set_ylabel("Harmful flip rate (%)"); ax.set_title("GSM8K: compression errors grow with length", fontsize=10)
ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(out / "flips_vs_length.png", dpi=150); fig.savefig(out / "flips_vs_length.pdf")

# ---- training-free agreement cascade (bs=1 energy) ----
# Run small and int4; accept their answer if they agree, else run fp16 and use it.
C = {v: D[v]["energy_est_j"].to_numpy(float) for v in V}
agree_all = valid & (ea["small"] == ea["int4"])
acc_casc = np.where(agree_all, ok["small"], ok["fp16"])
cost_casc = C["small"] + C["int4"] + np.where(agree_all, 0.0, C["fp16"])
casc = {}
for d in ["all"] + sorted(set(ds)):
    m = np.ones(len(ds), bool) if d == "all" else ds == d
    casc[d] = {"fp16_acc": float(ok["fp16"][m].mean()), "fp16_energy_j": float(C["fp16"][m].mean()),
               "cascade_acc": float(acc_casc[m].mean()), "cascade_energy_j": float(cost_casc[m].mean()),
               "escalation_rate": float((~agree_all[m]).mean())}
(out / "agreement_cascade.json").write_text(json.dumps(casc, indent=1))
print("\nagreement cascade (small+int4, escalate to fp16 on disagreement)")
print(pd.DataFrame(casc).T.round(3).to_string())
