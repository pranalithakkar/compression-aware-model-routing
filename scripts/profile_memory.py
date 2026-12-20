"""Peak GPU memory per variant: as deployed, and the minimum that still serves our workload.

Run on an exclusive GPU node with NO vLLM server running (this script starts its own):

    python scripts/profile_memory.py --variant fp16          # writes results/memory_fp16.json

Why a search: vLLM pre-allocates `gpu_memory_utilization` x GPU memory for weights,
activations, CUDA graphs and a KV-cache pool, so nvidia-smi during serving just shows
that budget (~36 GiB at 0.90) for every variant. The number that matters for routing is
the smallest budget at which the server still starts with max_model_len=4096 (vLLM
refuses to start if the KV pool cannot hold one full-length sequence) and serves the
heaviest real requests from our cache. We binary-search that budget and record:

  as_deployed      NVML device memory used at the default budget (0.90)
  min_footprint    NVML peak device memory at the smallest working budget, sampled
                   every 50 ms while serving the probe requests
  vllm_profile     vLLM's own startup breakdown (weights, activation peak, CUDA graphs,
                   KV pool), parsed from its log at both budgets; raw lines kept
  kv_analytic      KV bytes/token from the model config, and the KV needed by the
                   largest and p99 requests in the cache, at concurrency 1 and 64
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from carouter import load_yaml, read_jsonl  # noqa: E402
from carouter.memprof import kv_bytes_per_token, parse_vllm_memory, search_min_util  # noqa: E402
from carouter.serving import stream_chat, wait_for_server  # noqa: E402
from vllm_args import serve_args  # noqa: E402

import pynvml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True)
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--cache-dir", default="cache")
ap.add_argument("--out-dir", default="results")
ap.add_argument("--log-dir", default="slurm/logs")
ap.add_argument("--tol", type=float, default=0.0125, help="search tolerance (fraction of GPU)")
ap.add_argument("--start-timeout", type=int, default=900)
args = ap.parse_args()

GiB = 2**30
pynvml.nvmlInit()
H = pynvml.nvmlDeviceGetHandleByIndex(0)
TOTAL = pynvml.nvmlDeviceGetMemoryInfo(H).total
cfg = load_yaml("configs/models.yaml")
var = cfg["variants"][args.variant]


def used():
    return pynvml.nvmlDeviceGetMemoryInfo(H).used


def wait_until_free(baseline, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout and used() > baseline + 0.5 * GiB:
        time.sleep(2)
    return used()


# --- probe requests: the heaviest real request per dataset (prompt + output tokens) ----
subsets = {r["id"]: r for r in read_jsonl(args.subsets)}
cache_path = Path(args.cache_dir) / f"{args.variant}.jsonl"
rows = read_jsonl(cache_path) if cache_path.exists() else []
probes, token_stats = [], {}
if rows:
    for ds in sorted({r["dataset"] for r in rows}):
        rs = [r for r in rows if r["dataset"] == ds and r.get("prompt_tokens") is not None]
        tot = sorted((r["prompt_tokens"] or 0) + (r["output_tokens"] or 0) for r in rs)
        token_stats[ds] = {"max": tot[-1], "p99": tot[int(0.99 * (len(tot) - 1))],
                           "mean": sum(tot) / len(tot)}
        heavy = max(rs, key=lambda r: (r["prompt_tokens"] or 0) + (r["output_tokens"] or 0))
        probes.append(heavy["id"])
else:  # no cache on this machine: longest prompt text per dataset
    for ds in sorted({r["dataset"] for r in subsets.values()}):
        probes.append(max((r for r in subsets.values() if r["dataset"] == ds),
                          key=lambda r: len(r["prompt"]))["id"])
print(f"[{args.variant}] probe requests: {probes}", flush=True)


def run_server(util, tag):
    """Start vLLM at this budget, serve the probes, return a result dict (ok True/False)."""
    port = 8000 + int.from_bytes(os.urandom(2), "big") % 1000
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            port += 1
    log = Path(args.log_dir) / f"memprof-{args.variant}-{tag}-{os.environ.get('SLURM_JOB_ID', 'local')}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    before = used()
    res = {"util": util, "budget_gib": util * TOTAL / GiB, "ok": False, "log": str(log)}
    with open(log, "w") as fh:
        proc = subprocess.Popen(["vllm", "serve", *serve_args(args.variant, util), "--port", str(port)],
                                stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    peak, peak_serve, serving, stop = [0], [0], threading.Event(), threading.Event()

    def sampler():  # whole lifetime (startup profiling included) and serving-only peaks
        while not stop.is_set():
            u = used()
            peak[0] = max(peak[0], u)
            if serving.is_set():
                peak_serve[0] = max(peak_serve[0], u)
            time.sleep(0.05)

    threading.Thread(target=sampler, daemon=True).start()

    try:
        t0 = time.time()
        while proc.poll() is None and time.time() - t0 < args.start_timeout:
            try:
                wait_for_server(base, timeout=10)
                break
            except TimeoutError:
                continue
        if proc.poll() is not None:
            res["error"] = f"server exited with code {proc.returncode} during startup"
            return res
        if time.time() - t0 >= args.start_timeout:
            res["error"] = "startup timeout"
            return res
        res["startup_s"] = time.time() - t0
        res["used_after_load_gib"] = used() / GiB
        serving.set()
        res["probes"] = []
        for pid in probes:
            r = subsets[pid]
            out = stream_chat(base, args.variant, r["prompt"], r["max_new_tokens"])
            res["probes"].append({"id": pid, "prompt_tokens": out["prompt_tokens"],
                                  "output_tokens": out["output_tokens"],
                                  "finish_reason": out["finish_reason"]})
        time.sleep(0.1)
        res["peak_used_gib"] = max(peak_serve[0], used()) / GiB
        res["ok"] = True
    except Exception as e:  # any request failure = this budget does not serve the workload
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        stop.set()
        res["peak_used_incl_startup_gib"] = peak[0] / GiB
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        res["vllm_profile"] = parse_vllm_memory(log.read_text(errors="replace"))
        res["used_before_gib"] = before / GiB
        wait_until_free(baseline)
        print(f"[{args.variant}] util={util:.4f} ok={res['ok']} "
              f"peak={res.get('peak_used_gib', float('nan')):.2f} GiB {res.get('error', '')}",
              flush=True)
    return res


baseline = used()
default_util = cfg["serving"]["gpu_memory_utilization"]
deployed = run_server(default_util, "default")
if not deployed["ok"]:
    raise SystemExit(f"default budget failed: {deployed.get('error')}")

# lower end: weights alone barely fit; anything below cannot work, so no need to test it
lo = min(default_util - 2 * args.tol, (var["weights_gib"] * GiB + baseline) / TOTAL)
runs = {}


def ok(u):
    runs[u] = run_server(u, f"u{u:.4f}")
    return runs[u]["ok"]


min_util, trials = search_min_util(ok, lo, default_util, tol=args.tol)
best = runs.get(min_util, deployed)

# --- analytic KV cache size ------------------------------------------------------------
kv = {}
try:
    from transformers import AutoConfig
    hf = AutoConfig.from_pretrained(var["checkpoint"], revision=var["revision"])
    head_dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
    bpt = kv_bytes_per_token(hf.num_hidden_layers, hf.num_key_value_heads, head_dim, 2)
    kv = {"num_layers": hf.num_hidden_layers, "num_kv_heads": hf.num_key_value_heads,
          "head_dim": head_dim, "bytes_per_token": bpt,
          "max_model_len_gib": bpt * cfg["serving"]["max_model_len"] / GiB}
    for ds, st in token_stats.items():
        kv[ds] = {k: st[k] for k in ("max", "p99", "mean")}
        kv[ds]["kv_max_request_mib"] = bpt * st["max"] / 2**20
        kv[ds]["kv_64_concurrent_p99_gib"] = 64 * bpt * st["p99"] / GiB
except Exception as e:
    kv["error"] = f"{type(e).__name__}: {e}"

result = {
    "variant": args.variant, "checkpoint": var["checkpoint"], "weights_gib_checkpoint": var["weights_gib"],
    "gpu_name": (lambda n: n.decode() if isinstance(n, bytes) else n)(pynvml.nvmlDeviceGetName(H)),
    "gpu_total_gib": TOTAL / GiB, "baseline_used_gib": baseline / GiB,
    "max_model_len": cfg["serving"]["max_model_len"], "probes": probes, "search_tol": args.tol,
    "as_deployed": deployed,
    "min_util": min_util, "min_budget_gib": min_util * TOTAL / GiB,
    "min_footprint_peak_gib": best.get("peak_used_gib"),
    "min_footprint_run": best, "search_trials": [{"util": u, "ok": g} for u, g in trials],
    "kv_analytic": kv,
}
out = Path(args.out_dir) / f"memory_{args.variant}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
vp = deployed["vllm_profile"]
print(f"\n[{args.variant}] as deployed (util {default_util}): {deployed['peak_used_gib']:.2f} GiB used")
print(f"[{args.variant}] vLLM profile: weights {vp['weights_gib']} GiB, activation peak "
      f"{vp['activation_peak_gib']} GiB, CUDA graphs {vp['cuda_graph_gib']} GiB, KV pool "
      f"{vp['kv_cache_gib']} GiB ({vp['kv_cache_tokens']} tokens)")
print(f"[{args.variant}] minimum working budget: util {min_util:.4f} = {min_util * TOTAL / GiB:.2f} GiB; "
      f"measured peak {best.get('peak_used_gib', float('nan')):.2f} GiB")
if "bytes_per_token" in kv:
    print(f"[{args.variant}] KV: {kv['bytes_per_token'] / 1024:.0f} KiB/token; "
          f"one 4096-token sequence {kv['max_model_len_gib']:.3f} GiB")
print(f"wrote {out}")
