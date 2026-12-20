"""Execute routing plans against live vLLM servers and measure GPU energy.

Two deployments, same prompts and loads:
  solo       one variant alone on the GPU; runs the always_<variant> plans
  colocated  all variants served at once (one GPU, or one GPU each); runs the
             routed plans (oracle, task_rule, router_blind, router_aware)

For each (policy, load) run, exactly `load` requests are kept in flight; each
prompt goes to the server its plan names. Energy is the NVML counter summed
over the listed GPUs, across the whole run (so idle servers' power and
contention are included). Accuracy is re-scored from the live responses with
carouter.scoring.score_response.

Outputs (resume-safe, a finished (policy, load, repeat) is skipped):
  <out>/runs_<tag>.csv          one row per run: energy/query, accuracy, latency, mix
  <out>/requests_<tag>.jsonl    one row per request

    # solo (one server on :8000)
    python scripts/routed_load.py --plans plans/routing_plans.json --mode solo --variant int4 \
        --urls int4=http://127.0.0.1:8000 --tag solo_int4
    # colocated (three servers)
    python scripts/routed_load.py --plans plans/routing_plans.json --mode colocated \
        --urls fp16=http://127.0.0.1:8001 int4=http://127.0.0.1:8002 small=http://127.0.0.1:8003 \
        --tag colocated
"""
import argparse
import csv
import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter.scoring import score_response  # noqa: E402
from carouter.serving import GPUMeter, NullMeter, stream_chat, wait_for_server  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--plans", default="plans/routing_plans.json")
ap.add_argument("--mode", choices=["solo", "colocated"], required=True)
ap.add_argument("--variant", help="solo mode: which variant is being served")
ap.add_argument("--urls", nargs="+", required=True, help="variant=base_url ...")
ap.add_argument("--gpus", type=int, nargs="+", default=[0], help="GPU indices to meter (summed)")
ap.add_argument("--loads", type=int, nargs="*", help="subset of the plan's loads")
ap.add_argument("--policies", nargs="*", help="subset of policies")
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--cooldown", type=float, default=10.0, help="seconds idle between runs")
ap.add_argument("--idle-seconds", type=float, default=30.0)
ap.add_argument("--limit", type=int, help="first N prompts only (pilot)")
ap.add_argument("--retries", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out-dir", default="results/routed_load")
ap.add_argument("--tag", required=True)
ap.add_argument("--no-energy", action="store_true", help="dry run without NVML")
a = ap.parse_args()

P = json.loads(Path(a.plans).read_text())
prompts = P["prompts"][: a.limit] if a.limit else P["prompts"]
urls = dict(u.split("=", 1) for u in a.urls)
plans = [p for p in P["plans"] if p["mode"] == a.mode
         and (a.mode == "colocated" or p["solo_variant"] == a.variant)
         and (not a.loads or p["load"] in a.loads)
         and (not a.policies or p["policy"] in a.policies)]
need = {p["assign"][r["id"]] for p in plans for r in prompts}
missing = need - set(urls)
if missing:
    sys.exit(f"no URL for variant(s) {sorted(missing)}; pass --urls {' '.join(f'{v}=...' for v in sorted(missing))}")
if not plans:
    sys.exit("no plans match --mode/--variant/--loads/--policies")

out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
runs_csv, req_jsonl = out / f"runs_{a.tag}.csv", out / f"requests_{a.tag}.jsonl"
done = set()
if runs_csv.exists():
    with open(runs_csv) as f:
        done = {(r["policy"], int(r["load"]), int(r["repeat"])) for r in csv.DictReader(f)}

for v in sorted(need):
    served = wait_for_server(urls[v])
    print(f"server {v} at {urls[v]} serves '{served}'", flush=True)
    for r in prompts[:8]:                                      # warmup
        stream_chat(urls[v], v, r["prompt"], 32, a.seed)

meters = [NullMeter()] if a.no_energy else [GPUMeter(g) for g in a.gpus]


def energy():
    return sum(m.energy_j() for m in meters)


def idle_power(seconds):
    if a.no_energy:
        return float("nan")
    e0, t0 = energy(), time.perf_counter(); time.sleep(seconds)
    return (energy() - e0) / (time.perf_counter() - t0)


idle_w = idle_power(a.idle_seconds)
gpu_info = [m.info() for m in meters]
print(f"idle power (all metered GPUs, servers loaded): {idle_w:.1f} W", flush=True)


def one(r, variant):
    for attempt in range(a.retries + 1):
        try:
            o = stream_chat(urls[variant], variant, r["prompt"], r["max_new_tokens"], a.seed)
            s = score_response(r, o["response_text"])
            return {**o, **s, "error": None}
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            time.sleep(2 * (attempt + 1))
    return {"error": err, "correct": None}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * len(xs))) - 1))]


def append_row(path, row):
    """Append a row; if the file was written with other columns (an older version of this script),
    rewrite it with the union of columns so every row stays aligned with the header."""
    if path.exists():
        with open(path, newline="") as f:
            r = csv.DictReader(f); old_fields = r.fieldnames or []; old_rows = list(r)
        if old_fields != list(row):
            fields = old_fields + [k for k in row if k not in old_fields]
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(old_rows + [row])
            return
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=old_fields).writerow(row)
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)


fields = None
for rep in range(a.repeats):
    for p in plans:
        key = (p["policy"], p["load"], rep)
        if key in done:
            continue
        L = p["load"]
        order = prompts[:]; random.Random(a.seed + rep).shuffle(order)
        time.sleep(a.cooldown)
        procs0 = [getattr(m, "n_compute_procs", lambda: None)() for m in meters]
        e0, t0, t0_epoch = energy(), time.perf_counter(), time.time()
        with ThreadPoolExecutor(max_workers=L) as pool:
            outs = list(pool.map(lambda r: one(r, p["assign"][r["id"]]), order))
        wall, en, t1_epoch = time.perf_counter() - t0, energy() - e0, time.time()
        ok = [o for o in outs if o["error"] is None]
        with open(req_jsonl, "a") as f:
            for r, o in zip(order, outs):
                f.write(json.dumps({"tag": a.tag, "policy": p["policy"], "load": L, "repeat": rep,
                                    "id": r["id"], "dataset": r["dataset"],
                                    "variant": p["assign"][r["id"]], **o}) + "\n")
        mix = {v: sum(p["assign"][r["id"]] == v for r in prompts) / len(prompts) for v in P["order"]}
        row = {
            "tag": a.tag, "mode": a.mode, "policy": p["policy"], "load": L, "repeat": rep,
            "n": len(outs), "n_failed": len(outs) - len(ok),
            "accuracy": statistics.mean(bool(o["correct"]) for o in ok) if ok else float("nan"),
            "predicted_accuracy": p["predicted_sample_accuracy"],
            "energy_per_query_j": en / len(outs),
            "dyn_energy_per_query_j": (en - idle_w * wall) / len(outs),
            "model_predicted_j": p["predicted_full_test"]["mean_cost"],
            "wall_s": wall, "requests_per_s": len(outs) / wall,
            "e2e_p50_s": statistics.median(o["e2e_s"] for o in ok) if ok else float("nan"),
            "e2e_p95_s": pct([o["e2e_s"] for o in ok], 0.95) if ok else float("nan"),
            "ttft_p95_s": pct([o["ttft_s"] for o in ok], 0.95) if ok else float("nan"),
            "output_tokens": sum(o.get("output_tokens") or 0 for o in ok),
            "idle_power_w": idle_w, "gpus": " ".join(map(str, a.gpus)),
            "other_gpu_procs_at_start": json.dumps(procs0),
            "t_start_epoch": round(t0_epoch, 3), "t_end_epoch": round(t1_epoch, 3),
            **{f"mix_{v}": mix[v] for v in P["order"]},
        }
        append_row(runs_csv, row)
        print(f"{p['policy']:14s} L={L:<3d} rep={rep} acc={row['accuracy']:.3f} "
              f"J/q={row['energy_per_query_j']:.2f} (model {row['model_predicted_j']:.2f}) "
              f"wall={wall:.0f}s failed={row['n_failed']}", flush=True)

(out / f"meta_{a.tag}.json").write_text(json.dumps(
    {"mode": a.mode, "variant": a.variant, "urls": urls, "gpus": a.gpus, "gpu_info": gpu_info,
     "idle_power_w": idle_w, "plans": a.plans, "n_prompts": len(prompts)}, indent=1, default=str))
print("done ->", runs_csv)
