"""Statistics on the validated bs=1 cache: confidence intervals, paired accuracy
differences, routing headroom and oracle routers. No GPU needed.

    python scripts/analyze_cache.py            # prints tables, writes results/cache_stats.json

All intervals are 95% percentile bootstrap over prompts (seed 0, 2000 resamples).
Paired differences resample the same prompt ids for both variants.

Two oracles route each prompt to its cheapest correct variant; they differ only on
prompts no variant solves (accuracy is identical):
  oracle_small_fallback  unsolvable prompts go to the cheapest variant (optimistic)
  oracle_fp16_fallback   unsolvable prompts go to the most expensive variant; this is
                         the label the router trains on with none_policy: most_expensive
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--cache-dir", default="cache")
ap.add_argument("--variants", nargs="+", default=["fp16", "int4", "small"])
ap.add_argument("--cost", default="energy_est_j", help="per-prompt cost column for the oracles")
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/cache_stats.json")
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
cache = {v: pd.read_json(Path(args.cache_dir) / f"{v}.jsonl", lines=True).set_index("id")
         for v in args.variants}
ids = cache[args.variants[0]].index
for v, c in cache.items():
    if set(c.index) != set(ids):
        raise SystemExit(f"{v}: id set differs; run build_cache.py first")
cache = {v: c.loc[ids] for v, c in cache.items()}
dataset = cache[args.variants[0]]["dataset"].to_numpy()
groups = [(ds, dataset == ds) for ds in sorted(set(dataset))] + [("all", np.ones(len(ids), bool))]

# cost order measured from the cache (cheapest first), not assumed
order = sorted(args.variants, key=lambda v: cache[v][args.cost].mean())
base = order[-1]  # most expensive, the always-on baseline


def boot(x):
    """Percentile bootstrap CI of the mean, resampling prompts."""
    idx = rng.integers(0, len(x), (args.n_boot, len(x)))
    return [float(q) for q in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def correct(v, m):
    return cache[v]["correct"].to_numpy()[m].astype(float)


def cost(v, m):
    return cache[v][args.cost].to_numpy()[m]


stats = {"cost_metric": args.cost, "cost_order": order, "n_boot": args.n_boot, "seed": args.seed,
         "per_variant": {}, "paired_vs_" + base: {}, "headroom": {}, "oracles": {}}

print(f"cost order (by mean {args.cost}): {' < '.join(order)}\n")
print("accuracy and cost, 95% bootstrap CI")
for v in args.variants:
    stats["per_variant"][v] = {}
    for ds, m in groups:
        c, e, t = correct(v, m), cache[v]["energy_j"].to_numpy()[m], cache[v]["e2e_s"].to_numpy()[m]
        row = {"n": int(m.sum()), "accuracy": float(c.mean()), "accuracy_ci": boot(c),
               "energy_j": float(e.mean()), "energy_j_ci": boot(e),
               "e2e_s": float(t.mean()), "e2e_s_ci": boot(t)}
        stats["per_variant"][v][ds] = row
        print(f"  {v:6} {ds:6} acc {row['accuracy']:.3f} [{row['accuracy_ci'][0]:.3f}, "
              f"{row['accuracy_ci'][1]:.3f}]  energy {row['energy_j']:.1f} J "
              f"[{row['energy_j_ci'][0]:.1f}, {row['energy_j_ci'][1]:.1f}]")

print(f"\npaired accuracy difference vs {base} (points, same prompts)")
for v in args.variants:
    if v == base:
        continue
    stats["paired_vs_" + base][v] = {}
    for ds, m in groups:
        d = correct(v, m) - correct(base, m)
        lo, hi = boot(d)
        row = {"diff_points": 100 * float(d.mean()), "ci_points": [100 * lo, 100 * hi],
               "discordant": int((d != 0).sum()), "excludes_zero": bool(hi < 0 or lo > 0)}
        stats["paired_vs_" + base][v][ds] = row
        print(f"  {v:6} {ds:6} {row['diff_points']:+.2f} [{row['ci_points'][0]:+.2f}, "
              f"{row['ci_points'][1]:+.2f}]  discordant={row['discordant']}")

print("\nrouting headroom: share of prompts first solved by each variant (cheapest first)")
for ds, m in groups:
    C = np.stack([correct(v, m).astype(bool) for v in order], 1)
    ok = C.any(1)
    first = C.argmax(1)
    row = {f"first_{v}": float(((first == k) & ok).mean()) for k, v in enumerate(order)}
    row["none"] = float((~ok).mean())
    stats["headroom"][ds] = row
    print(f"  {ds:6} " + "  ".join(f"{k}={x:.1%}" for k, x in row.items()))

print(f"\noracle routers (cost = {args.cost}); always-{base} shown for reference")
for ds, m in groups:
    C = np.stack([correct(v, m).astype(bool) for v in order], 1)
    E = np.stack([cost(v, m) for v in order], 1)
    ok = C.any(1)
    out = {f"always_{base}": {"accuracy": float(C[:, -1].mean()), "cost": float(E[:, -1].mean())}}
    for name, fallback in [(f"oracle_{order[0]}_fallback", 0),
                           (f"oracle_{order[-1]}_fallback", len(order) - 1)]:
        pick = np.where(ok, C.argmax(1), fallback)
        e = E[np.arange(len(pick)), pick]
        out[name] = {"accuracy": float(ok.mean()), "cost": float(e.mean()), "cost_ci": boot(e),
                     "cost_reduction_vs_" + base: float(E[:, -1].mean() / e.mean())}
    stats["oracles"][ds] = out
    a = out[f"always_{base}"]
    print(f"  {ds:6} always-{base}: acc {a['accuracy']:.3f} at {a['cost']:.1f}  |  " + "  |  ".join(
        f"{k}: acc {r['accuracy']:.3f} at {r['cost']:.1f} ({r['cost_reduction_vs_' + base]:.2f}x less)"
        for k, r in out.items() if k.startswith("oracle")))

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(stats, indent=2))
print(f"\nwrote {args.out}")
