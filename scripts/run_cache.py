"""Sequential bs=1 measurement of one model variant against a running vLLM server.

Writes one raw record per (prompt, repeat) to cache/raw/<variant>[.<tag>].jsonl.
Resume-safe: rerunning the same command skips records already written, so a
pilot run is reused by the full run. Failed requests are retried and then
logged to *.errors.jsonl; they are never written as wrong answers.

    python scripts/run_cache.py --variant int4 --pilot 100      # 300-prompt pilot
    python scripts/run_cache.py --variant int4                  # full 15k (reuses pilot)
    python scripts/run_cache.py --variant int4 --dataset mmlu --pilot 200 --repeats 3 --tag audit
"""
import argparse
import json
import math
import random
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402
from carouter.serving import GPUMeter, NullMeter, stream_chat, wait_for_server  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, help="fp16 | int4 | small (names the cache file)")
ap.add_argument("--base-url", default="http://127.0.0.1:8000")
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--out-dir", default="cache/raw")
ap.add_argument("--tag", default="", help="suffix for side runs, e.g. 'audit'")
ap.add_argument("--dataset", nargs="*", help="restrict to these datasets")
ap.add_argument("--pilot", type=int, default=0, help="stratified sample: N prompts per dataset")
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--retries", type=int, default=3)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--idle-seconds", type=float, default=30.0)
ap.add_argument("--gpu-index", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-energy", action="store_true", help="dry run without NVML (energies NaN)")
args = ap.parse_args()


def get_json(path):
    try:
        with urllib.request.urlopen(args.base_url.rstrip("/") + path, timeout=10) as r:
            return json.loads(r.read())
    except Exception:
        return None


def append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


subsets = read_jsonl(args.subsets)
if args.dataset:
    subsets = [r for r in subsets if r["dataset"] in args.dataset]
if args.pilot:
    by_ds = {}
    for r in subsets:
        by_ds.setdefault(r["dataset"], []).append(r)
    subsets = [r for ds in sorted(by_ds)
               for r in random.Random(args.seed).sample(sorted(by_ds[ds], key=lambda r: r["id"]),
                                                        min(args.pilot, len(by_ds[ds])))]
# Interleave datasets so a partial run is still a stratified sample.
random.Random(args.seed).shuffle(subsets)

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
stem = args.variant + (f".{args.tag}" if args.tag else "")
out_path, err_path = out_dir / f"{stem}.jsonl", out_dir / f"{stem}.errors.jsonl"
done = set()
if out_path.exists():
    done = {(r["id"], r.get("repeat", 0)) for r in read_jsonl(out_path)}
todo = [(r, k) for k in range(args.repeats) for r in subsets if (r["id"], k) not in done]
print(f"{stem}: {len(done)} already done, {len(todo)} to run", flush=True)
if not todo:
    sys.exit(0)

model = wait_for_server(args.base_url)
meter = NullMeter() if args.no_energy else GPUMeter(args.gpu_index)
if meter.n_compute_procs() > 1:
    print(f"WARNING: {meter.n_compute_procs()} processes on the GPU; energy is only "
          "meaningful with exclusive use", flush=True)

for r in subsets[:args.warmup]:
    stream_chat(args.base_url, model, r["prompt"], min(r["max_new_tokens"], 64), args.seed)
idle_w = meter.idle_power_w(args.idle_seconds)
session = {
    "variant": args.variant, "tag": args.tag, "served_model": model,
    "started": datetime.now(timezone.utc).isoformat(), "idle_power_w": idle_w,
    "idle_seconds": args.idle_seconds, "warmup": args.warmup,
    "server_version": (get_json("/version") or {}).get("version"),
    **meter.info(),
}
append(out_dir / f"{stem}.sessions.jsonl", session)
print(f"model={model} idle_power_w={idle_w:.1f} gpu={session.get('gpu_name')}", flush=True)

t_start, n_ok, n_err = time.time(), 0, 0
for i, (r, k) in enumerate(todo, 1):
    for attempt in range(1, args.retries + 1):
        try:
            e0 = meter.energy_j()
            out = stream_chat(args.base_url, model, r["prompt"], r["max_new_tokens"], args.seed)
            e = meter.energy_j() - e0
            break
        except Exception as exc:  # network / server error: retry, never score
            if attempt == args.retries:
                append(err_path, {"id": r["id"], "repeat": k, "error": repr(exc),
                                  "time": datetime.now(timezone.utc).isoformat()})
                n_err += 1
                out = None
            else:
                time.sleep(5 * attempt)
    if out is None:
        continue
    append(out_path, {
        "id": r["id"], "dataset": r["dataset"], "variant": args.variant, "repeat": k,
        **out,
        "energy_j": e,
        "dyn_energy_j": e - idle_w * out["e2e_s"] if not math.isnan(e) else e,  # not clamped
        "idle_power_w": idle_w,
        "max_new_tokens": r["max_new_tokens"],
        "served_model": model,
        "time": datetime.now(timezone.utc).isoformat(),
    })
    n_ok += 1
    if i % 100 == 0 or i == len(todo):
        rate = (time.time() - t_start) / i
        print(f"[{i}/{len(todo)}] ok={n_ok} err={n_err} "
              f"eta={(len(todo) - i) * rate / 3600:.2f}h", flush=True)
print(f"done: ok={n_ok} err={n_err} -> {out_path}", flush=True)
