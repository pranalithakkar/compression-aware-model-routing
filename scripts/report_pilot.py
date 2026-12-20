"""Runtime forecast from the pilot, and the repeat-measurement energy audit.

    python scripts/report_pilot.py --variants fp16 int4 small
    python scripts/report_pilot.py --variants fp16 int4 small --audit-tag audit
"""
import argparse
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", required=True)
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--raw-dir", default="cache/raw")
ap.add_argument("--audit-tag", default="")
args = ap.parse_args()


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(q * len(xs)) - 1)]


n_total = Counter(r["dataset"] for r in read_jsonl(args.subsets))

print("Forecast for the full bs=1 cache (remaining prompts only)")
print(f"{'variant':7} {'dataset':6} {'n':>4} {'mean_s':>7} {'p95_s':>7} {'out_tok':>7} {'trunc%':>6} {'J/query':>8}")
grand = {}
for v in args.variants:
    raw = [r for r in read_jsonl(Path(args.raw_dir) / f"{v}.jsonl") if r.get("repeat", 0) == 0]
    hours_mean = hours_p95 = 0.0
    for ds in sorted(n_total):
        rs = [r for r in raw if r["dataset"] == ds]
        if not rs:
            continue
        e2e = [r["e2e_s"] for r in rs]
        remaining = n_total[ds] - len(rs)
        hours_mean += remaining * statistics.mean(e2e) / 3600
        hours_p95 += remaining * pct(e2e, 0.95) / 3600
        print(f"{v:7} {ds:6} {len(rs):4d} {statistics.mean(e2e):7.2f} {pct(e2e, .95):7.2f} "
              f"{statistics.mean(r['output_tokens'] or 0 for r in rs):7.0f} "
              f"{100 * sum(r['finish_reason'] == 'length' for r in rs) / len(rs):6.1f} "
              f"{statistics.mean(r['energy_j'] for r in rs):8.1f}")
    grand[v] = (hours_mean, hours_p95)
print()
for v, (m, p) in grand.items():
    print(f"{v}: ~{m:.1f} h expected (mean-based), <= {p:.1f} h pessimistic (every prompt at p95)")
print(f"sequential total: ~{sum(m for m, _ in grand.values()):.1f} h; "
      f"parallel (one job per variant): ~{max(m for m, _ in grand.values()):.1f} h")

if args.audit_tag:
    print("\nEnergy repeat audit (same prompt measured several times)")
    for v in args.variants:
        p = Path(args.raw_dir) / f"{v}.{args.audit_tag}.jsonl"
        if not p.exists():
            continue
        reps = defaultdict(list)
        for r in read_jsonl(p):
            reps[r["id"]].append(r)
        cv_e, cv_t, sd_dyn, neg, all_zero = [], [], [], 0, 0
        for rs in reps.values():
            e = [r["energy_j"] for r in rs]
            if len(rs) < 2 or not all(map(math.isfinite, e)):  # --no-energy dry runs
                continue
            t = [r["e2e_s"] for r in rs]
            if statistics.mean(e) > 0:
                cv_e.append(statistics.stdev(e) / statistics.mean(e))
            else:
                all_zero += 1  # counter never ticked during any repeat
            cv_t.append(statistics.stdev(t) / statistics.mean(t))
            sd_dyn.append(statistics.stdev(r["dyn_energy_j"] for r in rs))
            neg += sum(r["dyn_energy_j"] < 0 for r in rs)
        flat = [r for rs in reps.values() for r in rs if math.isfinite(r["energy_j"])]
        n = len(flat)
        if not cv_t:
            print(f"{v}: no repeated prompts with energy readings")
            continue
        print(f"{v}: {len(cv_t)} prompts x repeats; median CV energy_j={(statistics.median(cv_e) if cv_e else float('nan')):.3f} "
              f"(over {len(cv_e)} prompts; {all_zero} read 0 J on every repeat), "
              f"e2e_s={statistics.median(cv_t):.3f}; median SD dyn_energy_j={statistics.median(sd_dyn):.2f} J; "
              f"negative dyn_energy_j in {neg}/{n} measurements")
        # NVML's energy counter updates in steps, so a 50-100 ms request often reads
        # 0 J or a whole step. Per-request values are then unreliable; means are not.
        en = sorted(r["energy_j"] for r in flat)
        pw = sorted(r["energy_j"] / r["e2e_s"] for r in flat if r["e2e_s"] > 0)
        q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]
        mean_e = statistics.mean(en)
        sem = statistics.stdev(en) / math.sqrt(n)
        avg_w = sum(en) / sum(r["e2e_s"] for r in flat)
        time_based = statistics.mean(avg_w * r["e2e_s"] for r in flat)
        print(f"  counter quantization: {sum(x == 0 for x in en)}/{n} readings are 0 J; "
              f"energy_j p5/p50/p95 = {q(en, .05):.1f}/{q(en, .5):.1f}/{q(en, .95):.1f} J; "
              f"implied power p5/p50/p95 = {q(pw, .05):.0f}/{q(pw, .5):.0f}/{q(pw, .95):.0f} W")
        print(f"  mean energy_j = {mean_e:.2f} +/- {sem:.2f} J (SEM over {n}); average power {avg_w:.0f} W; "
              f"time-based estimate (avg power x e2e_s) mean = {time_based:.2f} J")
