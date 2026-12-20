"""Plot the concurrency sweep: energy per query and throughput vs concurrency.

Reads results/batch_sweep_<variant>.csv (scripts/sweep_concurrency.py) and writes
figures/sweep_energy_throughput.{pdf,png} plus a ratio table on stdout.

    python scripts/plot_sweep.py --variants fp16 int4 small
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["fp16", "int4", "small"])
ap.add_argument("--results-dir", default="results")
ap.add_argument("--out", default="figures/sweep_energy_throughput")
ap.add_argument("--suffix", default="", help="read batch_sweep_<v><suffix>.csv, e.g. '.n64'")
args = ap.parse_args()

# Fixed categorical order (validated: CVD and normal-vision separation pass; orange and
# aqua sit below 3:1 on white, so every line is also direct-labeled and has its own marker).
STYLE = {"fp16": ("#257de0", "o", "FP16 7B"), "int4": ("#f47230", "s", "INT4 (AWQ) 7B"),
         "small": ("#00b894", "^", "FP16 1.5B")}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

data = {}
for v in args.variants:
    p = Path(args.results_dir) / f"batch_sweep_{v}{args.suffix}.csv"
    if not p.exists():
        print(f"skip {v}: {p} not found")
        continue
    rows = sorted(csv.DictReader(open(p)), key=lambda r: int(r["batch_size"]))
    data[v] = {k: [float(r[k]) for r in rows] for k in rows[0] if k != "variant"}
if not data:
    raise SystemExit("no sweep files found")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "sans-serif"})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
panels = [("energy_per_query_j", "Energy per query (J, log scale)", True),
          ("throughput_tok_s", "Throughput (output tokens/s)", False)]
for ax, (key, title, logy) in zip(axes, panels):
    for v, d in data.items():
        color, marker, label = STYLE.get(v, ("#555555", "D", v))
        x, y = d["batch_size"], d[key]
        ax.plot(x, y, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.5, zorder=3)
        ax.annotate(label, (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xscale("log", base=2)
    xs = sorted({b for d in data.values() for b in d["batch_size"]})
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(int(b)) for b in xs])
    ax.set_xlim(xs[0] / 1.4, xs[-1] * 3.2)  # room for end labels
    if logy:
        ax.set_yscale("log")
        ys = [y for d in data.values() for y in d[key]]
        ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000) if min(ys) / 1.5 <= t <= max(ys) * 1.5]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f"{t:g}" for t in ticks])
    else:
        ax.set_ylim(0, None)
    ax.set_xlabel("Concurrent requests")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.8, which="major")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
print(f"wrote {out}.pdf / .png")

# Table view of the same numbers (also the accessible fallback for the figure).
base = "fp16" if "fp16" in data else next(iter(data))
print(f"\nconcurrency | " + " | ".join(f"{v} J/q" for v in data) + " | "
      + " | ".join(f"{v}/{base} energy" for v in data if v != base))
for i, b in enumerate(data[base]["batch_size"]):
    cells = [f"{data[v]['energy_per_query_j'][i]:.1f}" for v in data]
    ratios = [f"{data[v]['energy_per_query_j'][i] / data[base]['energy_per_query_j'][i]:.2f}x"
              for v in data if v != base]
    print(f"{int(b):>11} | " + " | ".join(cells) + " | " + " | ".join(ratios))
