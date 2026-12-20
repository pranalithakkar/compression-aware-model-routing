"""Concurrency sweep: how each variant's latency, throughput and energy change
with load. Separate from the bs=1 cache; run after the cache is complete.

The same stratified prompt sample is sent at each concurrency level with
exactly C requests in flight. Writes results/batch_sweep_<variant>.csv
(columns read by carouter.labels.cost_order_from_sweep).

    python scripts/sweep_concurrency.py --variant int4 --levels 1 8 32 64
"""
import argparse
import csv
import math
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402
from carouter.serving import GPUMeter, NullMeter, stream_chat, wait_for_server  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True)
ap.add_argument("--base-url", default="http://127.0.0.1:8000")
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--levels", type=int, nargs="+", default=[1, 8, 32, 64])
ap.add_argument("--n-per-dataset", type=int, default=64)
ap.add_argument("--gpu-index", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out-dir", default="results")
ap.add_argument("--no-energy", action="store_true")
args = ap.parse_args()


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(q * len(xs)) - 1)]


by_ds = {}
for r in read_jsonl(args.subsets):
    by_ds.setdefault(r["dataset"], []).append(r)
prompts = [r for ds in sorted(by_ds)
           for r in random.Random(args.seed).sample(sorted(by_ds[ds], key=lambda r: r["id"]),
                                                    args.n_per_dataset)]
random.Random(args.seed).shuffle(prompts)

model = wait_for_server(args.base_url)
meter = NullMeter() if args.no_energy else GPUMeter(args.gpu_index)
for r in prompts[:16]:
    stream_chat(args.base_url, model, r["prompt"], 32, args.seed)
idle_w = meter.idle_power_w(30.0 if not args.no_energy else 0.0)

rows = []
for c in args.levels:
    e0, t0 = meter.energy_j(), time.perf_counter()
    with ThreadPoolExecutor(max_workers=c) as pool:
        outs = list(pool.map(lambda r: stream_chat(args.base_url, model, r["prompt"],
                                                   r["max_new_tokens"], args.seed), prompts))
    wall, energy = time.perf_counter() - t0, meter.energy_j() - e0
    tokens = sum(o["output_tokens"] or 0 for o in outs)
    row = {
        "variant": args.variant, "batch_size": c, "n_requests": len(outs), "wall_s": wall,
        "throughput_tok_s": tokens / wall, "requests_per_s": len(outs) / wall,
        "ttft_p50_s": statistics.median(o["ttft_s"] for o in outs),
        "ttft_p95_s": pct([o["ttft_s"] for o in outs], 0.95),
        "e2e_p50_s": statistics.median(o["e2e_s"] for o in outs),
        "e2e_p95_s": pct([o["e2e_s"] for o in outs], 0.95),
        "energy_per_query_j": energy / len(outs),
        "energy_per_token_j": energy / max(tokens, 1),
        "dyn_energy_per_query_j": (energy - idle_w * wall) / len(outs),
        "idle_power_w": idle_w,
    }
    rows.append(row)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

out = Path(args.out_dir) / f"batch_sweep_{args.variant}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"-> {out}")
