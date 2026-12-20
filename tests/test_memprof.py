"""Peak-memory experiment: helpers, plus an end-to-end run of scripts/profile_memory.py
against a fake `vllm` executable and a fake pynvml (no GPU)."""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from carouter import write_jsonl
from carouter.memprof import kv_bytes_per_token, parse_vllm_memory, search_min_util

ROOT = Path(__file__).resolve().parent.parent

LOG = """INFO 12-13 [gpu_model_runner.py] Model loading took 14.2488 GiB and 9.1 seconds
INFO 12-13 [worker.py] Memory profiling takes 3.1 seconds. Total GPU memory: 39.39GiB; \
model weights take 14.25GiB; non_torch_memory takes 0.08GiB; PyTorch activation peak memory \
takes 1.43GiB; the rest of the memory reserved for KV Cache is 19.70GiB.
INFO 12-13 [kv_cache_utils.py] GPU KV cache size: 368,816 tokens
INFO 12-13 [gpu_model_runner.py] Graph capturing finished in 21 secs, took 0.52 GiB
INFO 12-13 [api_server.py] Starting vLLM API server on http://0.0.0.0:8000
"""


class Helpers(unittest.TestCase):
    def test_parse_vllm_memory(self):
        p = parse_vllm_memory(LOG)
        self.assertAlmostEqual(p["activation_peak_gib"], 1.43)
        self.assertAlmostEqual(p["non_torch_gib"], 0.08)
        self.assertAlmostEqual(p["kv_cache_gib"], 19.70)
        self.assertEqual(p["kv_cache_tokens"], 368816)
        self.assertAlmostEqual(p["cuda_graph_gib"], 0.52)
        self.assertIsNotNone(p["weights_gib"])
        self.assertNotIn("Starting vLLM API server", " ".join(p["raw_lines"]))

    def test_parse_vllm_035_format(self):
        log = ("INFO [gpu_worker.py:1237] Free memory on device (38.99/39.52 GiB) on startup. Desired "
               "GPU memory utilization is (0.9, 35.56 GiB). Actual usage is 14.46 GiB for consumed "
               "memory (weights + non-torch), 0.53 GiB for peak activation, and 0.46 GiB for "
               "CUDAGraph memory.\nINFO [extensible_kv_cache.py:710] Memory after warmup: 23.95 GiB "
               "free; 5856 KV cache blocks (20.02 GiB) fit within the requested 35.56 GiB.\n")
        p = parse_vllm_memory(log)
        self.assertAlmostEqual(p["weights_gib"], 14.46)
        self.assertAlmostEqual(p["activation_peak_gib"], 0.53)
        self.assertAlmostEqual(p["cuda_graph_gib"], 0.46)
        self.assertAlmostEqual(p["kv_cache_gib"], 20.02)

    def test_parse_missing_is_none(self):
        p = parse_vllm_memory("nothing useful here")
        self.assertTrue(all(p[k] is None for k in p if k != "raw_lines"))

    def test_search_min_util(self):
        threshold = 0.4321
        u, trials = search_min_util(lambda x: x >= threshold, 0.30, 0.90, tol=0.01)
        self.assertGreaterEqual(u, threshold)
        self.assertLess(u - threshold, 0.01)
        self.assertTrue(all(ok == (x >= threshold) for x, ok in trials))

    def test_kv_bytes_qwen(self):
        self.assertEqual(kv_bytes_per_token(28, 4, 128), 57344)   # Qwen2.5-7B: 56 KiB/token
        self.assertEqual(kv_bytes_per_token(28, 2, 128), 28672)   # Qwen2.5-1.5B: 28 KiB/token


FAKE_PYNVML = '''
import os
TOTAL = 40 * 2**30
class _M:
    def __init__(s, used): s.total, s.used = TOTAL, used
def nvmlInit(): pass
def nvmlDeviceGetHandleByIndex(i): return 0
def nvmlDeviceGetName(h): return "Fake A100"
def nvmlDeviceGetMemoryInfo(h):
    f = os.environ["FAKE_MEM_FILE"]
    used = int(open(f).read()) if os.path.exists(f) and open(f).read().strip() else 300 * 2**20
    return _M(used)
'''

# Starts only if util >= FAKE_MIN_UTIL; "uses" util * 40 GiB while alive; streams one answer.
FAKE_VLLM = '''#!/usr/bin/env python3
import json, os, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
a = sys.argv
util = float(a[a.index("--gpu-memory-utilization") + 1]); port = int(a[a.index("--port") + 1])
name = a[a.index("--served-model-name") + 1]
mem = os.environ["FAKE_MEM_FILE"]
print("INFO Model loading took 2.88 GiB", flush=True)
if util < float(os.environ["FAKE_MIN_UTIL"]):
    print("ValueError: To serve at least one request with max seq len (4096), 0.11 GiB KV cache is needed", flush=True)
    sys.exit(1)
print("INFO PyTorch activation peak memory takes 1.10GiB; the rest of the memory reserved for KV Cache is %.2fGiB." % (util * 40 - 4), flush=True)
print("INFO GPU KV cache size: 12,345 tokens", flush=True)
open(mem, "w").write(str(int(util * 40 * 2**30)))
def bye(*_):
    open(mem, "w").write(str(300 * 2**20)); sys.exit(0)
signal.signal(signal.SIGTERM, bye)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        b = json.dumps({"data": [{"id": name}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200); self.end_headers()
        for c in [{"choices": [{"delta": {"content": "Final answer: 2"}, "finish_reason": "stop"}]},
                  {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 4}}]:
            self.wfile.write(("data: " + json.dumps(c) + "\\n\\n").encode())
        self.wfile.write(b"data: [DONE]\\n\\n")
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


class EndToEnd(unittest.TestCase):
    def test_profile_memory_finds_minimum(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "bin").mkdir()
            (d / "bin" / "vllm").write_text(FAKE_VLLM)
            (d / "bin" / "vllm").chmod(0o755)
            (d / "mods").mkdir()
            (d / "mods" / "pynvml.py").write_text(FAKE_PYNVML)
            subsets = [{"id": "gsm8k-1", "dataset": "gsm8k", "prompt": "1+1?", "max_new_tokens": 1024},
                       {"id": "mmlu-1", "dataset": "mmlu", "prompt": "Pick", "max_new_tokens": 32}]
            write_jsonl(subsets, d / "subsets.jsonl")
            (d / "cache").mkdir()
            write_jsonl([
                {"id": "gsm8k-1", "dataset": "gsm8k", "prompt_tokens": 50, "output_tokens": 200},
                {"id": "mmlu-1", "dataset": "mmlu", "prompt_tokens": 90, "output_tokens": 5}],
                d / "cache" / "small.jsonl")
            env = dict(os.environ, PATH=f"{d / 'bin'}:{os.environ['PATH']}",
                       PYTHONPATH=f"{d / 'mods'}:{ROOT}", FAKE_MEM_FILE=str(d / "mem"),
                       FAKE_MIN_UTIL="0.2")
            r = subprocess.run(
                [sys.executable, "scripts/profile_memory.py", "--variant", "small",
                 "--subsets", str(d / "subsets.jsonl"), "--cache-dir", str(d / "cache"),
                 "--out-dir", str(d / "out"), "--log-dir", str(d / "logs"), "--tol", "0.02",
                 "--start-timeout", "60"],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            res = json.loads((d / "out" / "memory_small.json").read_text())
            self.assertTrue(res["as_deployed"]["ok"])
            self.assertAlmostEqual(res["as_deployed"]["peak_used_gib"], 36.0, places=1)
            self.assertGreaterEqual(res["min_util"], 0.2)
            self.assertLess(res["min_util"] - 0.2, 0.02 + 1e-9)
            self.assertAlmostEqual(res["min_footprint_peak_gib"], res["min_util"] * 40, places=1)
            self.assertTrue(any(not t["ok"] for t in res["search_trials"]))
            self.assertEqual(res["probes"], ["gsm8k-1", "mmlu-1"])
            self.assertAlmostEqual(res["as_deployed"]["vllm_profile"]["activation_peak_gib"], 1.10)


if __name__ == "__main__":
    unittest.main()
