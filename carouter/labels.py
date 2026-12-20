"""Join cached variant outputs and build 'cheapest sufficient variant' labels.

The cost order is *measured*, never assumed: by default variants are sorted by
mean per-query cost from the bs=1 cache; `cost_order_from_sweep` instead
orders them at a given serving batch size.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import read_jsonl

METRICS = ["correct", "e2e_s", "ttft_s", "energy_j", "dyn_energy_j", "energy_est_j",
           "dyn_energy_est_j", "output_tokens", "peak_mem_mib"]


def load_cache(cache_dir, variants, subsets_path=None):
    """Wide table: one row per prompt answered by *all* variants."""
    wide = None
    for v in variants:
        rows = read_jsonl(Path(cache_dir) / f"{v}.jsonl")
        d = pd.DataFrame(rows).drop_duplicates("id", keep="last").set_index("id")
        keep = {m: f"{m}_{v}" for m in METRICS if m in d}
        part = d[list(keep)].rename(columns=keep)
        if wide is None:
            wide = d[["dataset"]].join(part)
        else:
            wide = wide.join(part, how="inner")
    for v in variants:
        wide[f"correct_{v}"] = wide[f"correct_{v}"].astype(bool)
    if subsets_path:
        sub = pd.DataFrame(read_jsonl(subsets_path)).set_index("id")[["prompt", "question"]]
        wide = wide.join(sub, how="left")
    return wide.sort_index()


def load_meta(cache_dir, variants):
    out = {}
    for v in variants:
        p = Path(cache_dir) / f"{v}.meta.json"
        out[v] = json.loads(p.read_text()) if p.exists() else {}
    return out


def cost_order(df, variants, metric="energy_j"):
    """Variants sorted cheapest -> most expensive by mean measured cost."""
    return sorted(variants, key=lambda v: df[f"{metric}_{v}"].mean())


def cost_order_from_sweep(results_dir, variants, batch_size, metric="energy_per_query_j"):
    costs = {}
    for v in variants:
        s = pd.read_csv(Path(results_dir) / f"batch_sweep_{v}.csv")
        costs[v] = float(s.loc[s.batch_size == batch_size, metric].iloc[0])
    return sorted(variants, key=costs.get), costs


def cheapest_correct(df, order, none_policy="most_expensive"):
    """Label each prompt with the cheapest variant (in `order`) that answers it
    correctly. Prompts no variant solves get `none_policy`:
    'most_expensive' (default; safest fallback) or 'cheapest' (nothing to gain)."""
    C = np.stack([df[f"correct_{v}"].to_numpy() for v in order], axis=1)
    any_ok = C.any(axis=1)
    first = np.where(any_ok, C.argmax(axis=1),
                     len(order) - 1 if none_policy == "most_expensive" else 0)
    return pd.Series(np.array(order)[first], index=df.index, name="label"), any_ok


def label_stats(df, order):
    lab, any_ok = cheapest_correct(df, order)
    t = pd.crosstab(df["dataset"], lab).reindex(columns=order, fill_value=0)
    t["unsolved"] = pd.Series(~any_ok, index=df.index).groupby(df["dataset"]).sum()
    return t
