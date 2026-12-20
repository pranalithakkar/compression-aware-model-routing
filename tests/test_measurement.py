"""Serving & measurement pipeline against a fake vLLM streaming server (no GPU)."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from carouter import read_jsonl, write_jsonl
from carouter.serving import stream_chat

ROOT = Path(__file__).resolve().parent.parent
SUBSETS = [
    {"id": "gsm8k-1", "dataset": "gsm8k", "prompt": "1+1?", "reference": "2", "max_new_tokens": 1024},
    {"id": "gsm8k-2", "dataset": "gsm8k", "prompt": "2+2?", "reference": "4", "max_new_tokens": 1024},
    {"id": "mmlu-1", "dataset": "mmlu", "prompt": "Pick", "reference": "B", "max_new_tokens": 32},
    {"id": "nq-1", "dataset": "nq", "prompt": "Who?", "reference": ["Ada Lovelace"], "max_new_tokens": 64},
]
ANSWERS = {"1+1?": "1+1=2\nFinal answer: 2", "2+2?": "Final answer: 5",
           "Pick": "Final answer: B", "Who?": "Final answer: Ada Lovelace"}


class FakeVLLM(BaseHTTPRequestHandler):
    fail_next = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = {"/v1/models": {"data": [{"id": "fake"}]}, "/version": {"version": "test"}}[self.path]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert req["temperature"] == 0.0 and req["repetition_penalty"] == 1.0
        if FakeVLLM.fail_next:
            FakeVLLM.fail_next -= 1
            self.send_response(500)
            self.end_headers()
            return
        text = ANSWERS.get(req["messages"][0]["content"], "ok")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        words = text.split(" ")
        for i, w in enumerate(words):
            delta = {"content": w + (" " if i < len(words) - 1 else "")}
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode())
        done = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": len(words)}}
        for c in (done, usage):
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


class TestMeasurement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        write_jsonl(SUBSETS, self.tmp / "subsets.jsonl")

    def runner(self, *extra):
        return run("scripts/run_cache.py", "--variant", "int4", "--base-url", self.url,
                   "--subsets", str(self.tmp / "subsets.jsonl"), "--out-dir", str(self.tmp / "raw"),
                   "--no-energy", "--warmup", "1", "--idle-seconds", "0", "--retries", "2", *extra)

    def test_stream_chat(self):
        out = stream_chat(self.url, "fake", "1+1?", 16)
        self.assertEqual(out["response_text"], ANSWERS["1+1?"])
        self.assertEqual((out["output_tokens"], out["finish_reason"]), (3, "stop"))
        self.assertLessEqual(out["ttft_s"], out["e2e_s"])

    def test_pilot_then_resume(self):
        p = self.runner("--pilot", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        raw = read_jsonl(self.tmp / "raw/int4.jsonl")
        self.assertEqual(sorted(r["dataset"] for r in raw), ["gsm8k", "mmlu", "nq"])
        p = self.runner()
        self.assertIn("3 already done, 1 to run", p.stdout)
        self.assertEqual(len(read_jsonl(self.tmp / "raw/int4.jsonl")), 4)

    def test_failed_request_is_logged_not_scored(self):
        FakeVLLM.fail_next = 2  # exhausts both retries of the first request after warm-up
        self.runner("--dataset", "mmlu", "--warmup", "0")
        self.assertEqual(len(read_jsonl(self.tmp / "raw/int4.errors.jsonl")), 1)
        self.assertFalse((self.tmp / "raw/int4.jsonl").exists())

    def raw(self, variant, ids, energy=1.0):
        rows = [{"id": s["id"], "dataset": s["dataset"], "repeat": 0, "response_text": ANSWERS[s["prompt"]],
                 "energy_j": energy, "dyn_energy_j": 0.5, "e2e_s": 0.1, "ttft_s": 0.01,
                 "output_tokens": 3, "prompt_tokens": 7, "finish_reason": "stop"}
                for s in SUBSETS if s["id"] in ids]
        write_jsonl(rows, self.tmp / f"raw/{variant}.jsonl")
        write_jsonl([{"served_model": variant, "server_version": "test", "idle_power_w": 60.0,
                      "idle_seconds": 30, "warmup": 20}], self.tmp / f"raw/{variant}.sessions.jsonl")

    def build(self, *variants):
        return run("scripts/build_cache.py", "--variants", *variants, "--subsets", str(self.tmp / "subsets.jsonl"),
                   "--raw-dir", str(self.tmp / "raw"), "--out-dir", str(self.tmp / "cache"))

    def test_build_scores_and_validates(self):
        ids = {s["id"] for s in SUBSETS}
        self.raw("fp16", ids)
        self.raw("int4", ids)
        p = self.build("fp16", "int4")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        rows = {r["id"]: r for r in read_jsonl(self.tmp / "cache/int4.jsonl")}
        self.assertEqual([rows[i]["correct"] for i in ("gsm8k-1", "gsm8k-2", "mmlu-1", "nq-1")],
                         [True, False, True, True])
        meta = json.loads((self.tmp / "cache/int4.meta.json").read_text())
        self.assertEqual((meta["idle_power_w"], meta["quantization"]), (60.0, "awq_marlin"))

    def test_build_energy_estimate_keeps_totals(self):
        # Quantized counter: requests read 0 J or a whole step; the estimate keeps
        # each dataset's total but spreads it by request time.
        ids = {s["id"] for s in SUBSETS}
        self.raw("fp16", ids)
        rows = read_jsonl(self.tmp / "raw/fp16.jsonl")
        for k, r in enumerate(rows):
            r["energy_j"], r["e2e_s"] = (0.0, 0.05) if k % 2 else (30.0, 0.15)
        write_jsonl(rows, self.tmp / "raw/fp16.jsonl")
        p = self.build("fp16")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = read_jsonl(self.tmp / "cache/fp16.jsonl")
        meta = json.loads((self.tmp / "cache/fp16.meta.json").read_text())
        for ds in {r["dataset"] for r in out}:
            sub = [r for r in out if r["dataset"] == ds]
            self.assertAlmostEqual(sum(r["energy_est_j"] for r in sub), sum(r["energy_j"] for r in sub))
            for r in sub:
                self.assertAlmostEqual(r["energy_est_j"], meta["avg_power_w"][ds] * r["e2e_s"])
                self.assertAlmostEqual(r["dyn_energy_est_j"], (meta["avg_power_w"][ds] - 60.0) * r["e2e_s"])
                if sum(x["energy_j"] for x in sub) > 0:  # a 0 J request still gets a share
                    self.assertGreater(r["energy_est_j"], 0)

    def test_build_rejects_mismatched_ids_and_nan(self):
        self.raw("fp16", {s["id"] for s in SUBSETS})
        self.raw("int4", {"gsm8k-1", "mmlu-1"}, energy=float("nan"))
        p = self.build("fp16", "int4")
        self.assertEqual(p.returncode, 1)
        self.assertIn("ID set differs", p.stdout)
        self.assertIn("non-finite", p.stdout)


if __name__ == "__main__":
    unittest.main()
