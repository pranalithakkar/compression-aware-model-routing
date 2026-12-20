"""Load-aware cost model for routing among separately served variants.

Each variant runs on its own server. With L concurrent requests in the system
and a routing mix f (f_v = share of traffic sent to v), variant v serves at
effective concurrency b_v = max(1, L * f_v). Its per-query energy scales with
b_v as measured by the concurrency sweep:

    c_v(x; b) = c_v(x; 1) * r_v(b),   r_v(b) = E_v(b) / E_v(1)

where c_v(x; 1) is the bs=1 measured cost of prompt x (cache) and E_v(b) is the
sweep's mean energy per query, interpolated in log-log between measured
batch sizes and held flat outside them.

Consequences the router must handle:
  * Compression's advantage depends on load (INT4/FP16 ratio rises with b).
  * Splitting traffic fragments batches: a mix pays a higher per-query cost
    on every variant than a single variant serving all traffic.

Assumptions: one GPU per variant; energy of an unused server is not counted;
the per-prompt bs=1 cost scales by the variant-level ratio r_v(b).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class SweepCurves:
    def __init__(self, results_dir, variants, metric="energy_per_query_j"):
        self.b, self.logr = {}, {}
        for v in variants:
            s = pd.read_csv(Path(results_dir) / f"batch_sweep_{v}.csv").sort_values("batch_size")
            b = s["batch_size"].to_numpy(float); e = s[metric].to_numpy(float)
            self.b[v] = np.log(b)
            self.logr[v] = np.log(e / e[b == 1][0])

    def ratio(self, v, b):
        """r_v(b) = E_v(b) / E_v(1), log-log interpolated, flat outside range."""
        lb = np.log(np.clip(np.asarray(b, float), 1.0, None))
        return np.exp(np.interp(lb, self.b[v], self.logr[v]))


def mix_costs(C1, choice_idx, order, curves, L):
    """Per-query costs under load L for a routing assignment.
    C1: (n, V) bs=1 costs. Returns (per-query cost array, effective b per variant)."""
    n, V = C1.shape
    f = np.bincount(choice_idx, minlength=V) / n
    b = {v: max(1.0, L * f[j]) for j, v in enumerate(order)}
    r = np.array([curves.ratio(v, b[v]) for v in order])
    return C1[np.arange(n), choice_idx] * r[choice_idx], b


def evaluate(C1, correct, choice_idx, order, curves, L):
    cost, b = mix_costs(C1, choice_idx, order, curves, L)
    out = {"accuracy": float(correct[np.arange(len(choice_idx)), choice_idx].mean()),
           "mean_cost": float(cost.mean())}
    for j, v in enumerate(order):
        out[f"frac_{v}"] = float((choice_idx == j).mean())
        out[f"b_{v}"] = float(b[v])
    return out


def utility_choice(Pc, unit_costs, lam):
    c = np.asarray(unit_costs, float); c = c / c.max()
    return (Pc - lam * c[None, :]).argmax(1)


def load_aware_choice(Pc, C1, order, curves, L, lam, iters=20):
    """Utility routing whose per-variant cost reflects the load each variant
    will actually see. Costs depend on the mix and the mix on costs, so iterate
    to a fixed point (damped; stops when the mix stops changing)."""
    unit = C1.mean(0)
    ch = utility_choice(Pc, unit, lam)
    for _ in range(iters):
        f = np.bincount(ch, minlength=len(order)) / len(ch)
        r = np.array([curves.ratio(v, max(1.0, L * f[j])) for j, v in enumerate(order)])
        new = utility_choice(Pc, unit * r, lam)
        if (new == ch).all():
            break
        ch = new
    return ch
