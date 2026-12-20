"""Slide/report figures from the bs=1 cache and the fp16 energy audit.

    python scripts/plot_systems.py            # reads cache/, writes figures/*.{pdf,png}

Figures:
  cost_accuracy      energy/query vs accuracy per dataset, with 95% CIs and two oracle routers
                     (filled star: unsolvable prompts to small; hollow: to fp16)
  bandwidth_bound    max tokens/s allowed by HBM bandwidth vs observed (GSM8K)
  routing_headroom   share of prompts first solved by small / int4 / fp16 / none
  counter_resolution distribution of raw NVML energy readings in the repeat audit
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache-dir", default="cache")
ap.add_argument("--out-dir", default="figures")
ap.add_argument("--hbm-tb-s", type=float, default=1.555, help="A100-40GB HBM2 bandwidth")
args = ap.parse_args()

# Same fixed categorical order and colors as plot_sweep.py (validated palette).
VARIANTS = ["fp16", "int4", "small"]
STYLE = {"fp16": ("#257de0", "o", "FP16 7B"), "int4": ("#f47230", "s", "INT4 (AWQ) 7B"),
         "small": ("#00b894", "^", "FP16 1.5B")}
DATASETS = [("gsm8k", "GSM8K"), ("mmlu", "MMLU"), ("nq", "NQ")]
INK, INK2, GRID, NONE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#c9c9c9"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "sans-serif"})
out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {out / name}.pdf / .png")


cache = {v: pd.read_json(Path(args.cache_dir) / f"{v}.jsonl", lines=True).set_index("id")
         for v in VARIANTS}
meta = {v: json.load(open(Path(args.cache_dir) / f"{v}.meta.json")) for v in VARIANTS}
ids = cache["fp16"].index
for v in VARIANTS:
    assert set(cache[v].index) == set(ids), f"{v}: id set differs from fp16"
cache = {v: c.loc[ids] for v, c in cache.items()}
order = ["small", "int4", "fp16"]  # cheapest first (measured)


def boot_ci(x, n=2000):
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def oracle(mask):
    C = np.stack([cache[v].loc[mask, "correct"].astype(bool).to_numpy() for v in order], 1)
    E = np.stack([cache[v].loc[mask, "energy_est_j"].to_numpy() for v in order], 1)
    ok = C.any(1)
    first = np.where(ok, C.argmax(1), 0)
    return C, ok, first, E[np.arange(len(first)), first]


# 1. Cost vs accuracy -------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), constrained_layout=True)
print("\ncost_accuracy table")
for ax, (ds, name) in zip(axes, DATASETS):
    m = (cache["fp16"].dataset == ds).to_numpy()
    for v in VARIANTS:
        g = cache[v][m]
        c, e = g.correct.astype(float).to_numpy(), g.energy_j.to_numpy()
        acc, half = c.mean(), 1.96 * np.sqrt(c.mean() * (1 - c.mean()) / len(c))
        lo, hi = boot_ci(e)
        color, marker, label = STYLE[v]
        ax.errorbar(e.mean(), acc, yerr=half, xerr=[[e.mean() - lo], [hi - e.mean()]],
                    fmt=marker, color=color, ms=8, mec="white", mew=1.5, elinewidth=1.5,
                    capsize=0, zorder=3)
        ax.annotate(label, (e.mean(), acc), xytext=(0, -12), textcoords="offset points",
                    ha="center", va="top", fontsize=8.5, color=INK)
        print(f"{ds:6} {v:6} acc={acc:.3f}±{half:.3f} E={e.mean():.1f} [{lo:.1f},{hi:.1f}]")
    C, ok, first, oe = oracle(m)
    E3 = np.stack([cache[v].loc[m, "energy_est_j"].to_numpy() for v in order], 1)
    oe_fb = E3[np.arange(len(first)), np.where(ok, first, len(order) - 1)]  # fp16 fallback
    ax.plot(oe.mean(), ok.mean(), marker="*", ms=13, color=INK, mec="white", mew=1, zorder=4)
    ax.plot(oe_fb.mean(), ok.mean(), marker="*", ms=13, color="white", mec=INK, mew=1.2,
            zorder=4)
    ax.annotate("Oracle", (np.sqrt(oe.mean() * oe_fb.mean()), ok.mean()), xytext=(0, 9),
                textcoords="offset points", ha="center", fontsize=8.5, color=INK,
                fontweight="bold")
    print(f"{ds:6} oracle acc={ok.mean():.3f} E={oe.mean():.1f} (fp16 fallback {oe_fb.mean():.1f})")
    ax.set_xscale("log")
    xs = [cache[v][m].energy_j.mean() for v in VARIANTS] + [oe.mean(), oe_fb.mean()]
    ax.set_xlim(min(xs) / 1.6, max(xs) * 1.6)
    ticks = [t for t in (3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000)
             if min(xs) / 1.6 <= t <= max(xs) * 1.6]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ys = [cache[v][m].correct.mean() for v in VARIANTS] + [ok.mean()]
    pad = (max(ys) - min(ys)) * 0.25 + 0.02
    ax.set_ylim(min(ys) - pad * 1.3, min(max(ys) + pad, 1.0))
    ax.set_title(name, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("Energy per query (J, log scale)")
    clean(ax, "both")
axes[0].set_ylabel("Accuracy")
from matplotlib.lines import Line2D  # noqa: E402
axes[0].legend(handles=[
    Line2D([], [], ls="", marker="*", ms=11, color=INK, mec="white", label="Oracle, unsolved → small"),
    Line2D([], [], ls="", marker="*", ms=11, color="white", mec=INK, label="Oracle, unsolved → FP16 7B")],
    loc="lower right", frameon=False, fontsize=8, handletextpad=0.2)
save(fig, "cost_accuracy")

# 2. Bandwidth bound vs observed (GSM8K) --------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
x = np.arange(len(VARIANTS))
w = 0.38
print("\nbandwidth_bound table (GSM8K)")
for i, v in enumerate(VARIANTS):
    g = cache[v][cache[v].dataset == "gsm8k"]
    obs = g.output_tokens.sum() / g.e2e_s.sum()
    bound = args.hbm_tb_s * 1e12 / (meta[v]["weights_gib"] * 2**30)
    color = STYLE[v][0]
    ax.bar(i - w / 2 - 0.01, bound, w, color="white", edgecolor=color, lw=1.5, hatch="///",
           zorder=2)
    ax.bar(i + w / 2 + 0.01, obs, w, color=color, edgecolor="white", lw=0, zorder=2)
    ax.annotate(f"{bound:.0f}", (i - w / 2, bound), xytext=(0, 3), textcoords="offset points",
                ha="center", fontsize=9, color=INK2)
    ax.annotate(f"{obs:.0f}\n({obs / bound:.0%})", (i + w / 2, obs), xytext=(0, 3),
                textcoords="offset points", ha="center", fontsize=9, color=INK)
    print(f"{v:6} bound={bound:.0f} observed={obs:.0f} ({obs / bound:.0%})")
ax.set_xticks(x, [STYLE[v][2] for v in VARIANTS])
ax.set_ylabel("Output tokens/s")
ax.set_ylim(0, 600)
ax.set_title("Batch-1 decode: bandwidth limit (hatched) vs measured on GSM8K",
             loc="left", fontsize=10, color=INK)
clean(ax)
save(fig, "bandwidth_bound")

# 3. Routing headroom ----------------------------------------------------------------------
cats = [("small", "Solved by FP16 1.5B", STYLE["small"][0]),
        ("int4", "First solved by INT4 7B", STYLE["int4"][0]),
        ("fp16", "Only FP16 7B solves", STYLE["fp16"][0]),
        ("none", "No variant solves", NONE)]
rows = DATASETS + [("all", "All")]
fig, ax = plt.subplots(figsize=(8, 3.0), constrained_layout=True)
print("\nrouting_headroom table (% of prompts)")
for r, (ds, name) in enumerate(rows):
    m = np.ones(len(ids), bool) if ds == "all" else (cache["fp16"].dataset == ds).to_numpy()
    _, ok, first, _ = oracle(m)
    shares = [((first == k) & ok).mean() for k in range(3)] + [(~ok).mean()]
    left = 0.0
    y = len(rows) - 1 - r
    for (key, _, color), s in zip(cats, shares):
        ax.barh(y, s, left=left, height=0.62, color=color, edgecolor="white", lw=2, zorder=2)
        if s >= 0.06:
            ax.text(left + s / 2, y, f"{s:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if key != "none" else INK)
        left += s
    print(f"{name:6} " + "  ".join(f"{k}={s:.1%}" for (k, _, _), s in zip(cats, shares)))
ax.set_yticks(range(len(rows)), [n for _, n in rows][::-1])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("Share of prompts (variants tried cheapest first)")
ax.legend(handles=[matplotlib.patches.Patch(color=c, label=lab) for _, lab, c in cats],
          ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5,
          handlelength=1.2, columnspacing=1.2)
clean(ax, "x")
save(fig, "routing_headroom")

# 4. Counter resolution (fp16 MMLU repeat audit) --------------------------------------------
audit_path = Path(args.cache_dir) / "raw" / "fp16.audit.jsonl"
if audit_path.exists():
    a = pd.read_json(audit_path, lines=True)
    e = a.energy_j.to_numpy()
    fig, ax = plt.subplots(figsize=(6, 3.2), constrained_layout=True)
    ax.hist(e, bins=np.arange(0, max(e.max(), 60) + 2, 2), color=STYLE["fp16"][0],
            edgecolor="white", lw=1, zorder=2)
    ax.axvline(e.mean(), color=INK, lw=1.5, ls="--", zorder=3)
    ax.annotate(f"mean {e.mean():.1f} J", (e.mean(), ax.get_ylim()[1] * 0.92), xytext=(-6, 0),
                textcoords="offset points", ha="right", fontsize=9, color=INK)
    zero = (e == 0).mean()
    ax.annotate(f"{zero:.0%} of readings are exactly 0 J;\nmost others read one ~28 J counter step",
                (1, (e < 2).sum()), xytext=(50, (e < 2).sum()), textcoords="data",
                fontsize=9, color=INK, va="center",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    ax.set_xlabel("Raw NVML energy per request (J), fp16 MMLU, 200 prompts × 3 repeats")
    ax.set_ylabel("Requests")
    ax.set_title("The energy counter is too coarse for 70 ms requests", loc="left",
                 fontsize=10, color=INK)
    clean(ax)
    save(fig, "counter_resolution")
    print(f"\ncounter_resolution: n={len(e)} zero={zero:.1%} mean={e.mean():.2f} "
          f"p50={np.median(e):.1f}")
