"""SYNTHETIC data for testing the offline pipeline without a GPU.

Writes data/subsets.jsonl and cache/<variant>.jsonl + .meta.json with
plausible correlations: each prompt has a latent difficulty that is partly
visible in its text; correctness is correlated across variants; costs scale
with output length and per-variant speed. Numbers are NOT real measurements.

    python scripts/make_synthetic_cache.py --out-root /tmp/synth
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out-root", default=".")
ap.add_argument("--n", type=int, default=600, help="per dataset")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
root = Path(a.out_root)

EASY = ["apple", "dog", "red", "sum", "add", "simple", "city", "river"]
HARD = ["integral", "quantum", "jurisprudence", "eigenvalue", "thermodynamic",
        "epistemology", "stochastic", "combinatorial"]
# variant: (skill, per-output-token seconds, prefill s, power W, weights GiB)
VARIANTS = {"fp16": (2.0, 0.024, 0.030, 260, 14.2), "int4": (1.7, 0.016, 0.034, 210, 5.2),
            "small": (0.6, 0.009, 0.012, 170, 2.9)}
DS = {"gsm8k": (1.0, 180), "mmlu": (0.4, 3), "nq": (0.7, 6)}  # base difficulty, mean out toks

recs, latent = [], []
for ds, (base, _) in DS.items():
    for i in range(a.n):
        d = base + rng.normal(0, 1)
        k = int(np.clip(round(2 + 2 * (d - base) + rng.normal(0, 0.7)), 0, 6))
        words = list(rng.choice(HARD, k)) + list(rng.choice(EASY, 6 - k))
        rng.shuffle(words)
        q = f"[{ds}] question about " + " ".join(words)
        recs.append({"id": f"{ds}-{i}", "dataset": ds, "question": q, "prompt": q,
                     "reference": "x", "max_new_tokens": 512, "meta": {"synthetic": True}})
        latent.append(d)
latent = np.array(latent)
shared = rng.normal(0, 0.6, len(recs))
write_jsonl(recs, root / "data/subsets.jsonl")

(root / "cache").mkdir(parents=True, exist_ok=True)
for v, (skill, tpo, pre, pw, wg) in VARIANTS.items():
    logit = 1.6 * (skill - latent) + shared + rng.normal(0, 0.4, len(recs))
    corr = rng.random(len(recs)) < 1 / (1 + np.exp(-logit))
    rows = []
    for r, c in zip(recs, corr):
        mo = DS[r["dataset"]][1]
        ot = max(1, int(rng.gamma(4, mo / 4)))
        e2e = pre + tpo * ot
        rows.append({"id": r["id"], "dataset": r["dataset"], "variant": v, "output": "",
                     "correct": bool(c), "output_tokens": ot, "ttft_s": pre, "e2e_s": e2e,
                     "energy_j": e2e * pw, "dyn_energy_j": e2e * (pw - 60),
                     "peak_mem_mib": wg * 1024 + 500})
    write_jsonl(rows, root / f"cache/{v}.jsonl")
    (root / f"cache/{v}.meta.json").write_text(json.dumps(
        {"variant": v, "synthetic": True, "weights_gib": wg, "idle_power_w": 60}))
    print(v, "acc=", round(corr.mean(), 3))
print("synthetic data ->", root)
