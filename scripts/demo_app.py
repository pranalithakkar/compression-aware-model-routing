#!/usr/bin/env python
"""Browser UI for the router demo. Python standard library only, no extra installs.

    python scripts/demo_app.py --cache ~/Downloads/cache
    then open http://localhost:8000

The page lets you
  * type a prompt (choose a task template: math / multiple choice / fact / none),
  * pick one of the talk's four examples or a random held-out test prompt,
  * drag the threshold to see how the choice and the energy change,
  * for dataset prompts, see what each model actually answered and its measured energy.

Routing runs on this machine's CPU with the trained MiniLM router (about 40 ms per prompt).
If the embedding model cannot be loaded (no internet on first use), dataset prompts still
work from the router's saved test-set predictions; typed prompts are then disabled.

Options: --run DIR (router run, default results/router/three__minilm), --port 8000,
         --cache DIR (folder with fp16.jsonl, int4.jsonl, small.jsonl; optional),
         --serve small=URL int4=URL fp16=URL  (optional: vLLM servers; typed prompts are then
         actually answered by the chosen model, e.g. through an SSH tunnel to HPC).
"""
import argparse
import csv
import json
import pickle
import random
import re
import sys
import time
import urllib.request
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from carouter import read_jsonl  # noqa: E402
from carouter.scoring import candidate, extract_choice, extract_number, normalize_nq  # noqa: E402
from carouter.serving import stream_chat  # noqa: E402
from demo_route import EXAMPLES, NAMES, POLICIES, TASKS, load_run, templates  # noqa: E402

MAX_TOKENS = {"gsm8k": 1024, "mmlu": 32, "nq": 64, "typed": 256}

STATE = {}


def setup(a):
    print(f"loading router from {a.run} ...", flush=True)
    try:
        blob, emb = load_run(a.run)
        emb.transform(["warm up"])
    except Exception as e:  # noqa: BLE001
        blob, emb = pickle.loads((Path(a.run) / "routers.pkl").read_bytes()), None
        print(f"  could not load the embedding model ({type(e).__name__}): typed prompts disabled,"
              " dataset prompts use saved predictions")
    order = blob["order"]
    saved = {}
    with open(Path(a.run) / "predictions.csv") as f:
        for row in csv.DictReader(f):
            saved[row["id"]] = [float(row[f"p_correctness_{v}"]) for v in order]
    subsets = {r["id"]: r for r in read_jsonl(a.subsets)}
    cache = a.cache
    if cache is None:
        for c in (ROOT / "cache", ROOT.parent / "cachezip/cache"):
            if (c / "fp16.jsonl").exists():
                cache = c
                break
    stored = {}
    if cache and Path(cache, "fp16.jsonl").exists():
        for v in order:
            for r in read_jsonl(Path(cache) / f"{v}.jsonl"):
                if r["id"] in saved:  # test prompts only
                    stored.setdefault(r["id"], {})[v] = {
                        "answer": r.get("extracted_answer"), "correct": bool(r["correct"]),
                        "energy": round(float(r.get("energy_est_j") or r["energy_j"])),
                        "text": r.get("response_text", ""), "seconds": round(float(r["e2e_s"]), 2),
                        "tokens": r.get("output_tokens")}
        print(f"  stored answers for {len(stored)} test prompts from {cache}")
    else:
        print("  no cache given: stored answers will not be shown (use --cache DIR)")
    servers = {}
    for spec in a.serve or []:
        v, _, url = spec.partition("=")
        if v not in order or not url:
            sys.exit(f"--serve expects small=URL, int4=URL or fp16=URL, got {spec!r}")
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=5) as resp:
                servers[v] = (url, json.loads(resp.read())["data"][0]["id"])
            print(f"  {v}: live model server {url} ({servers[v][1]})")
        except Exception as e:  # noqa: BLE001
            print(f"  {v}: server {url} not reachable ({type(e).__name__}); typed prompts routed to it will not run")
    # Only unambiguous matches with complete held-out cached responses.
    lookup = {}
    for pid in saved:
        rec = subsets[pid]
        key = (rec["dataset"], normalize_question(question_text(rec)))
        lookup.setdefault(key, []).append(pid)
    lookup = {key: ids[0] for key, ids in lookup.items()
              if len(ids) == 1 and all(v in stored.get(ids[0], {}) for v in order)}
    STATE.update(cache_lookup=lookup, blob=blob, emb=emb, order=order, saved=saved, subsets=subsets, servers=servers,
                 stored=stored, tmpl=templates(subsets), test_ids=sorted(saved))


def question_text(rec):
    if rec["dataset"] == "mmlu":
        return rec["prompt"].split("Question: ", 1)[1]
    return rec["question"]


def normalize_question(text):
    # Preserve internal punctuation, numbers, and mathematical operators.
    return re.sub(r"\s+", " ", text.strip()).casefold().rstrip("?").rstrip()


def route_payload(text=None, task="raw", pid=None):
    s = STATE
    r = s["blob"]["routers"]["correctness"]
    out = {"order": s["order"], "names": [NAMES[v] for v in s["order"]],
           "costs": [round(float(s["blob"]["costs"][v])) for v in s["order"]]}
    if pid:
        rec = s["subsets"][pid]
        out.update(id=pid, dataset=rec["dataset"], question=question_text(rec),
                   reference=rec.get("reference"), stored=s["stored"].get(pid))
        if s["emb"] is None:
            out.update(P=s["saved"][pid], ms=None, source="saved prediction")
            return out
        full = rec["prompt"]
    else:
        if s["emb"] is None:
            return {"error": "Typed prompts need the embedding model, which could not be loaded."}
        full = text if task == "raw" else s["tmpl"][TASKS[task]] + text
        out.update(question=text, dataset=TASKS.get(task, "typed"), full_prompt=full)
        matched = s["cache_lookup"].get((TASKS.get(task), normalize_question(text)))
        if matched:
            rec = s["subsets"][matched]
            # Route the exact benchmark prompt so cached inference corresponds
            # to the same input used by the live router.
            full = rec["prompt"]
            out.update(id=matched, cache_match=True, reference=rec.get("reference"),
                       stored=s["stored"][matched], full_prompt=full)
    t = time.perf_counter()
    X = s["emb"].transform([full])
    P = r.p_correct(X)[0]
    out.update(P=[float(p) for p in P], ms=(time.perf_counter() - t) * 1000, source="live")
    return out


def run_live(variant, prompt, dataset):
    """Send the prompt to the chosen model's vLLM server (only if --serve gave one)."""
    if variant not in STATE["servers"]:
        return {"error": "no server"}
    url, model = STATE["servers"][variant]
    try:
        r = stream_chat(url, model, prompt, MAX_TOKENS.get(dataset, 256))
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    text, _ = candidate(r["response_text"], multiline=(dataset == "nq"))
    ans = {"gsm8k": lambda t: extract_number(t), "mmlu": extract_choice,
           "nq": lambda t: normalize_nq(t) or None}.get(dataset, lambda t: None)(text)
    return {"text": r["response_text"], "answer": None if ans is None else str(ans),
            "seconds": round(r["e2e_s"], 2), "tokens": r.get("output_tokens")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = STATE
        if self.path == "/":
            return self._send(PAGE, "text/html")
        if self.path == "/config":
            kn = s["blob"]["selected_knobs"]
            ex = [{"id": i, "dataset": s["subsets"][i]["dataset"],
                   "question": question_text(s["subsets"][i])} for i in EXAMPLES]
            return self._send(json.dumps({
                "live": s["emb"] is not None, "examples": ex,
                "tau": {k: kn[v] for k, v in POLICIES.items()},
                "has_stored": bool(s["stored"]), "servers": sorted(s["servers"]),
                "embedder": s["blob"]["embedder_name"].split("/")[-1]}))
        self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/run":
            return self._send(json.dumps(run_live(req.get("variant"), req.get("prompt", ""),
                                                  req.get("dataset", "typed"))))
        if req.get("random"):
            pool = [i for i in STATE["test_ids"] if not req.get("dataset") or
                    STATE["subsets"][i]["dataset"] == req["dataset"]]
            req["id"] = random.choice(pool)
        try:
            out = route_payload(req.get("text"), req.get("task", "raw"), req.get("id"))
        except Exception as e:  # noqa: BLE001
            out = {"error": f"{type(e).__name__}: {e}"}
        self._send(json.dumps(out))


PAGE = (ROOT / "scripts" / "demo_app.html").read_text() if (ROOT / "scripts" / "demo_app.html").exists() else "<p>demo_app.html missing</p>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(ROOT / "results/router/three__minilm"))
    ap.add_argument("--subsets", default=str(ROOT / "data/subsets.jsonl"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--serve", nargs="*", metavar="VARIANT=URL")
    a = ap.parse_args()
    setup(a)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"\nDemo ready: open http://localhost:{a.port}   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
