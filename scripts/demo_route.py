#!/usr/bin/env python
"""Live demo: show how the trained router picks a model for one prompt.

Runs on a laptop CPU in well under a second per prompt (MiniLM + logistic
regression). No GPU or vLLM server is needed: for prompts from our dataset it
also shows what each model actually answered, from the frozen cache.

Examples
  # the four prompts used in the talk (held-out test prompts)
  python scripts/demo_route.py --examples

  # one prompt from the dataset, by id
  python scripts/demo_route.py --id gsm8k-387

  # your own text; --task wraps it in that task's prompt template
  python scripts/demo_route.py --task math "A shirt costs $20 and is 25% off. What do I pay?"
  python scripts/demo_route.py --task fact "who wrote pride and prejudice"

  # interactive: type prompts, empty line to quit
  python scripts/demo_route.py --task fact

Options
  --run DIR       trained router run (default results/router/three__minilm)
  --policy P      within1 (default, tau 0.85: 58.6% at 145 J) or strict
                  (tau 0.925: matches FP16 at 212 J). Both chosen on validation.
  --cache DIR     cache with each model's stored answers (default: cache/,
                  falls back to ../cachezip/cache)
"""
import argparse
import textwrap
import pickle
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")  # sklearn version warnings when unpickling

from carouter import read_jsonl  # noqa: E402
from carouter.embed import make_embedder  # noqa: E402

EXAMPLES = ["gsm8k-387", "gsm8k-train-7336", "mmlu-13994", "gsm8k-train-7135"]
NAMES = {"small": "FP16 1.5B", "int4": "INT4 (AWQ) 7B", "fp16": "FP16 7B"}
POLICIES = {"within1": "correctness|threshold|0.01", "strict": "correctness|threshold|0.0"}
TASKS = {"math": "gsm8k", "mcq": "mmlu", "fact": "nq"}

B, DIM, GRN, RED, CYN, END = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[36m", "\033[0m"


def load_run(run):
    blob = pickle.loads((Path(run) / "routers.pkl").read_bytes())
    emb = blob["embedder"]
    if emb is None:  # sentence-transformers models are not pickled; rebuild by name
        emb = make_embedder(blob["embedder_name"]).fit([])
    return blob, emb


def templates(subsets):
    """Prompt prefix per dataset, taken from the first record of each."""
    out = {}
    for r in subsets.values():
        if r["dataset"] not in out:
            out[r["dataset"]] = r["prompt"].split("Question:")[0] + "Question: "
    return out


def stored_answers(cache_dir, ids):
    out = {}
    if cache_dir is None:
        return out
    for v in NAMES:
        f = Path(cache_dir) / f"{v}.jsonl"
        if not f.exists():
            continue
        for r in read_jsonl(f):
            if r["id"] in ids:
                out.setdefault(r["id"], {})[v] = r
    return out


def bar(p, tau, width=40):
    n = int(round(p * width))
    mark = int(round(tau * width))
    cells = ["#" if i < n else " " for i in range(width)]
    cells[min(mark, width - 1)] = "|"
    return "".join(cells)


def show(text, X, blob, tau, label, rec=None, stored=None, t_ms=None, P=None):
    r = blob["routers"]["correctness"]
    order, costs = blob["order"], blob["costs"]
    if P is None:
        P = r.p_correct(X)[0]
    ok = [i for i, p in enumerate(P) if p >= tau]
    choice = order[ok[0] if ok else len(order) - 1]
    print(f"\n{B}Prompt{END} ({label}):")
    for line in textwrap.wrap(" ".join(text.split()), 100)[:6]:
        print(f"  {line}")
    print(f"\n  {DIM}P(correct) per model; | = threshold {tau:.3f}; pick the cheapest model above it{END}")
    for v, p in zip(order, P):
        pick = f"  {GRN}{B}<- chosen{END}" if v == choice else ""
        print(f"  {NAMES[v]:<14} [{bar(p, tau)}] {p:5.2f}   ~{costs[v]:4.0f} J{pick}")
    saving = 1 - costs[choice] / costs[order[-1]]
    note = "nobody is confident, so it falls back to FP16" if choice == order[-1] and max(P) < tau else ""
    print(f"\n  {B}Route -> {NAMES[choice]}{END}  (average energy {costs[choice]:.0f} J vs {costs[order[-1]]:.0f} J"
          f" for FP16: {saving:.0%} less){(' - ' + note) if note else ''}")
    if t_ms is not None:
        print(f"  {DIM}routing took {t_ms:.0f} ms on this CPU{END}")
    if rec is not None:
        print(f"\n  {DIM}What each model actually answered (stored outputs, reference = {rec.get('reference')}):{END}")
        for v in order:
            s = (stored or {}).get(v)
            if not s:
                continue
            ok = f"{GRN}correct{END}" if s["correct"] else f"{RED}wrong{END}"
            ans = s.get("extracted_answer") or "(no final answer)"
            star = "  <- chosen" if v == choice else ""
            print(f"  {NAMES[v]:<14} {str(ans)[:40]:<40} {ok}  {s.get('energy_est_j', 0):5.0f} J{star}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*")
    ap.add_argument("--run", default=str(ROOT / "results/router/three__minilm"))
    ap.add_argument("--policy", choices=list(POLICIES), default="within1")
    ap.add_argument("--task", choices=list(TASKS) + ["raw"], default="raw")
    ap.add_argument("--id", action="append", default=[])
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--subsets", default=str(ROOT / "data/subsets.jsonl"))
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()

    print(f"{DIM}loading router from {a.run} ...{END}", flush=True)
    try:
        blob, emb = load_run(a.run)
    except Exception as e:  # noqa: BLE001  e.g. no internet to fetch the embedding model
        blob, emb = pickle.loads((Path(a.run) / "routers.pkl").read_bytes()), None
        print(f"{DIM}could not load the embedding model ({type(e).__name__}); dataset prompts will use"
              f" the router's saved test-set predictions, typed prompts are unavailable{END}")
    saved = {}
    pf = Path(a.run) / "predictions.csv"
    if emb is None and pf.exists():
        import csv
        for row in csv.DictReader(open(pf)):
            saved[row["id"]] = [float(row[f"p_correctness_{v}"]) for v in blob["order"]]
    tau = blob["selected_knobs"][POLICIES[a.policy]]
    subsets = {r["id"]: r for r in read_jsonl(a.subsets)}
    tmpl = templates(subsets)
    cache = a.cache
    if cache is None:
        for c in (ROOT / "cache", ROOT.parent / "cachezip/cache"):
            if (c / "fp16.jsonl").exists():
                cache = c
                break
    if emb is not None:
        emb.transform(["warm up"])  # first call loads the model; keep it out of the timing

    ids = (EXAMPLES if a.examples else []) + a.id
    stored = stored_answers(cache, set(ids))
    for i in ids:
        rec = subsets[i]
        if emb is None:
            if i not in saved:
                print(f"no saved prediction for {i}")
                continue
            show(rec["question"], None, blob, tau, f"{i}, held-out test prompt (saved prediction)",
                 rec, stored.get(i), P=saved[i])
        else:
            t = time.perf_counter()
            X = emb.transform([rec["prompt"]])
            ms = (time.perf_counter() - t) * 1000
            show(rec["question"], X, blob, tau, f"{i}, held-out test prompt", rec, stored.get(i), ms)
        if a.examples and i != ids[-1]:
            input(f"\n{DIM}[enter for next]{END}")

    def run_text(txt):
        full = txt if a.task == "raw" else tmpl[TASKS[a.task]] + txt
        t = time.perf_counter()
        X = emb.transform([full])
        ms = (time.perf_counter() - t) * 1000
        show(txt, X, blob, tau, f"typed, task template: {a.task}", t_ms=ms)

    if emb is None:
        return
    if a.text:
        run_text(" ".join(a.text))
    elif not ids:
        print(f"Type a prompt (task template: {a.task}); empty line to quit.")
        while True:
            try:
                txt = input(f"\n{CYN}> {END}").strip()
            except EOFError:
                break
            if not txt:
                break
            run_text(txt)


if __name__ == "__main__":
    main()
