"""Collect per-token log-probabilities from one variant (default: small) for a
confidence-based cascade. Accuracy-only: no energy is measured, so a shared
GPU (e.g. a CIMS CUDA machine) is fine. Greedy decoding, same prompts and
max_new_tokens as the cache. Resume-safe.

    vllm serve $(python scripts/vllm_args.py small) --port 8000 &
    python scripts/run_logprobs.py --variant small --url http://127.0.0.1:8000

Writes cache/logprobs_<variant>.jsonl: id, dataset, response_text, correct
(re-scored), and confidence features:
  mean_lp, min_lp, sum_lp, n_tokens   over all generated tokens
  tail_mean_lp                        mean over the last 16 tokens (where the answer is)
  tail_min_lp                         min over the last 16 tokens
"""
import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import read_jsonl  # noqa: E402
from carouter.scoring import score_response  # noqa: E402
from carouter.serving import wait_for_server  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="small")
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--ids-from", default="results/router/three__tfidf__none_fp16/predictions.csv",
                help="CSV with an 'id' column (default: the router's test split); 'all' for every prompt")
ap.add_argument("--limit", type=int)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--tail", type=int, default=16)
ap.add_argument("--out", default=None)
a = ap.parse_args()

sub = read_jsonl(a.subsets)
if a.ids_from != "all":
    import csv
    with open(a.ids_from) as f:
        keep = {r["id"] for r in csv.DictReader(f)}
    sub = [r for r in sub if r["id"] in keep]
sub = sub[: a.limit] if a.limit else sub
out = Path(a.out or f"cache/logprobs_{a.variant}.jsonl"); out.parent.mkdir(parents=True, exist_ok=True)
done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
todo = [r for r in sub if r["id"] not in done]
print(f"{len(done)} done, {len(todo)} to run", flush=True)
wait_for_server(a.url)


def call(r, retries=3):
    body = {"model": a.variant, "messages": [{"role": "user", "content": r["prompt"]}],
            "max_tokens": r["max_new_tokens"], "temperature": 0.0, "top_p": 1.0, "seed": 0,
            "repetition_penalty": 1.0, "logprobs": True, "top_logprobs": 0}
    for k in range(retries + 1):
        try:
            req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                j = json.loads(resp.read())
            ch = j["choices"][0]
            lps = [t["logprob"] for t in (ch.get("logprobs") or {}).get("content") or []]
            text = ch["message"]["content"] or ""
            tail = lps[-a.tail:] if lps else [0.0]
            s = score_response(r, text)
            return {"id": r["id"], "dataset": r["dataset"], "variant": a.variant, "response_text": text,
                    "finish_reason": ch.get("finish_reason"), **s, "n_tokens": len(lps),
                    "mean_lp": sum(lps) / len(lps) if lps else 0.0, "min_lp": min(lps) if lps else 0.0,
                    "sum_lp": sum(lps), "tail_mean_lp": sum(tail) / len(tail), "tail_min_lp": min(tail)}
        except Exception as e:  # noqa: BLE001
            err = repr(e); time.sleep(2 * (k + 1))
    print(f"FAILED {r['id']}: {err}", flush=True)
    return None


t0 = time.time(); n = 0
with ThreadPoolExecutor(max_workers=a.workers) as pool, open(out, "a") as f:
    for row in pool.map(call, todo):
        if row is None:
            continue
        f.write(json.dumps(row) + "\n"); f.flush(); n += 1
        if n % 200 == 0:
            print(f"  {n}/{len(todo)} ({(time.time() - t0) / n:.2f}s/prompt amortized)", flush=True)
print(f"done: {n} new rows -> {out}")
