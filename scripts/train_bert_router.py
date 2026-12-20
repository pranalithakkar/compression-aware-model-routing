"""RouteLLM-style BERT classifier router (GPU recommended).

Fine-tunes a BERT encoder with one sigmoid output per variant (P(variant answers
correctly)), on the FIT split only, early-stopped on a 10% inner hold-out of
FIT. Writes probabilities for VAL and TEST, which
`scripts/router_baselines.py --external bert=<out>` turns into operating points
under the same protocol as every other router. Needs only data/router_labels.csv
(scripts/export_labels.py) and data/subsets.jsonl, not the cache.

    python scripts/train_bert_router.py --model bert-base-uncased --out results/router/bert_router/probs.csv
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="data/router_labels.csv")
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--variants", nargs="+", default=["small", "int4", "fp16"])
ap.add_argument("--model", default="bert-base-uncased")
ap.add_argument("--field", default="prompt")
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, help="use only the first N prompts of each split (smoke test)")
ap.add_argument("--out", default="results/router/bert_router/probs.csv")
a = ap.parse_args()

from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
lab = pd.read_csv(a.labels).set_index("id")
text = {r["id"]: r[a.field] for r in read_jsonl(a.subsets)}
lab = lab[lab.index.isin(text.keys())]
if a.limit:
    lab = pd.concat([g.head(a.limit) for _, g in lab.groupby("split")])
Ycols = [f"correct_{v}" for v in a.variants]
fit = lab[lab.split == "fit"]
rng = np.random.default_rng(a.seed); perm = rng.permutation(len(fit)); n_ho = max(1, int(0.1 * len(fit)))
hold, fit_in = fit.iloc[np.sort(perm[:n_ho])], fit.iloc[np.sort(perm[n_ho:])]
print(f"device {dev} | fit {len(fit_in)} hold-out {len(hold)} val {(lab.split == 'val').sum()} test {(lab.split == 'test').sum()}")

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(
    a.model, num_labels=len(a.variants), problem_type="multi_label_classification").to(dev)


def batches(frame, shuffle=False):
    ids = frame.index.to_numpy()
    if shuffle:
        ids = ids[rng.permutation(len(ids))]
    for s in range(0, len(ids), a.batch):
        b = ids[s:s + a.batch]
        enc = tok([text[i] for i in b], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        y = torch.tensor(frame.loc[b, Ycols].to_numpy().astype(np.float32))
        yield b, {k: v.to(dev) for k, v in enc.items()}, y.to(dev)


def predict(frame):
    model.eval(); out, ids = [], []
    with torch.no_grad():
        for b, enc, _ in batches(frame):
            out.append(torch.sigmoid(model(**enc).logits).float().cpu().numpy()); ids += list(b)
    return ids, np.concatenate(out)


def bce(frame):
    _, p = predict(frame); y = frame[Ycols].to_numpy().astype(float); p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
steps = a.epochs * math.ceil(len(fit_in) / a.batch)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
lossf = torch.nn.BCEWithLogitsLoss()
best, bad, state, hist = 1e9, 0, None, []
for ep in range(a.epochs):
    model.train(); t0 = time.time()
    for _, enc, y in batches(fit_in, shuffle=True):
        opt.zero_grad(); loss = lossf(model(**enc).logits, y); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    hl = bce(hold); hist.append({"epoch": ep + 1, "holdout_bce": hl, "seconds": round(time.time() - t0)})
    print(hist[-1], flush=True)
    if hl < best - 1e-4:
        best, bad = hl, 0
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience:
            break
model.load_state_dict(state)

rows = []
for split in ["val", "test"]:
    ids, p = predict(lab[lab.split == split])
    rows.append(pd.DataFrame({"id": ids, "split": split, **{f"p_{v}": p[:, j] for j, v in enumerate(a.variants)}}))
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
pd.concat(rows).to_csv(out, index=False)
(out.parent / "train_info.json").write_text(json.dumps({"model": a.model, "history": hist, "best_holdout_bce": best,
                                                        "args": vars(a)}, indent=1))
print("->", out)
