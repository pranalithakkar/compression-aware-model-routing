"""Score raw runs and write the router-facing cache, then validate it.

Reads cache/raw/<variant>.jsonl (repeat 0), scores each response with
carouter.scoring.score_response, writes cache/<variant>.jsonl and
cache/<variant>.meta.json (contract: docs/INTERFACES.md). Exits non-zero if
validation fails, so a broken cache is never handed off.

    python scripts/build_cache.py --variants fp16 int4 small
    python scripts/build_cache.py --variants fp16 int4 small --partial   # pilot
"""
import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from carouter import load_yaml, read_jsonl, write_jsonl  # noqa: E402
from carouter.scoring import score_response  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", required=True)
ap.add_argument("--subsets", default="data/subsets.jsonl")
ap.add_argument("--raw-dir", default="cache/raw")
ap.add_argument("--out-dir", default="cache")
ap.add_argument("--partial", action="store_true",
                help="allow fewer than all prompts (pilot); still requires identical ID sets")
args = ap.parse_args()

subsets = {r["id"]: r for r in read_jsonl(args.subsets)}
models = load_yaml("configs/models.yaml")["variants"]
problems, id_sets = [], {}


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


for v in args.variants:
    raw_path = Path(args.raw_dir) / f"{v}.jsonl"
    raw = [r for r in read_jsonl(raw_path) if r.get("repeat", 0) == 0]
    by_id = {r["id"]: r for r in raw}  # last write wins on a resumed duplicate
    rows = []
    for i, r in by_id.items():
        if i not in subsets:
            problems.append(f"{v}: unknown id {i}")
            continue
        ref = subsets[i]
        if r["dataset"] != ref["dataset"]:
            problems.append(f"{v}: {i} dataset {r['dataset']} != {ref['dataset']}")
        if not (finite(r["energy_j"]) and finite(r["e2e_s"])):
            problems.append(f"{v}: {i} non-finite energy_j/e2e_s")
        rows.append({k: r.get(k) for k in (
            "id", "dataset", "energy_j", "dyn_energy_j", "e2e_s", "ttft_s", "output_tokens",
            "prompt_tokens", "finish_reason", "response_text")}
            | score_response(ref, r["response_text"]))
    sessions = read_jsonl(Path(args.raw_dir) / f"{v}.sessions.jsonl")
    idle_w = statistics.median(s["idle_power_w"] for s in sessions)
    # NVML's energy counter ticks in coarse steps, so a 50-150 ms request reads 0 J
    # or a whole step (MMLU repeat audit: per-prompt CV 0.87 vs 0.03 for latency).
    # energy_est_j spreads the measured energy of a (variant, dataset) over its
    # requests in proportion to their time: same total, far less per-prompt noise.
    avg_power = {}
    for ds in sorted({r["dataset"] for r in rows}):
        ok = [r for r in rows if r["dataset"] == ds and finite(r["energy_j"]) and finite(r["e2e_s"])]
        t_sum = sum(r["e2e_s"] for r in ok)
        avg_power[ds] = sum(r["energy_j"] for r in ok) / t_sum if t_sum > 0 else float("nan")
    for r in rows:
        p_ds = avg_power[r["dataset"]]
        r["energy_est_j"] = p_ds * r["e2e_s"] if finite(r["e2e_s"]) else float("nan")
        r["dyn_energy_est_j"] = (p_ds - idle_w) * r["e2e_s"] if finite(r["e2e_s"]) else float("nan")
    write_jsonl(rows, Path(args.out_dir) / f"{v}.jsonl")
    id_sets[v] = set(by_id)

    errors = Path(args.raw_dir) / f"{v}.errors.jsonl"
    unresolved = {e["id"] for e in read_jsonl(errors) if e.get("repeat", 0) == 0} - set(by_id) \
        if errors.exists() else set()
    if unresolved:
        problems.append(f"{v}: {len(unresolved)} failed requests never succeeded; rerun run_cache.py")
    last = sessions[-1]
    meta = {
        "variant": v, **models[v],
        "served_model": last["served_model"], "server_version": last["server_version"],
        "gpu_name": last.get("gpu_name"), "gpu_uuids": sorted({s.get("gpu_uuid") for s in sessions} - {None}),
        "driver_version": last.get("driver_version"),
        "idle_power_w": idle_w,
        "avg_power_w": avg_power,
        "energy_est_procedure": "energy_est_j = avg_power_w[dataset] * e2e_s, where avg_power_w[dataset] "
                                "= sum(energy_j) / sum(e2e_s) over this variant's requests on that dataset",
        "idle_power_procedure": f"NVML energy delta over {last['idle_seconds']}s with model loaded, "
                                f"after {last['warmup']} warm-up requests, once per session",
        "sessions": sessions,
        "n_records": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / max(len(rows), 1),
        "truncated": sum(r["finish_reason"] == "length" for r in rows),
    }
    (Path(args.out_dir) / f"{v}.meta.json").write_text(json.dumps(meta, indent=2))
    acc = Counter((r["dataset"], r["correct"]) for r in rows)
    print(f"{v}: {len(rows)} prompts, acc={meta['accuracy']:.3f} "
          + " ".join(f"{d}={acc[(d, True)] / max(acc[(d, True)] + acc[(d, False)], 1):.3f}"
                     for d in ("gsm8k", "mmlu", "nq"))
          + f", truncated={meta['truncated']}, unparsed={sum(r['parse_status'] == 'unparsed' for r in rows)}")

first = id_sets[args.variants[0]]
for v, ids in id_sets.items():
    if ids != first:
        problems.append(f"{v}: ID set differs from {args.variants[0]} "
                        f"({len(ids - first)} extra, {len(first - ids)} missing)")
    if not args.partial and ids != set(subsets):
        problems.append(f"{v}: {len(set(subsets) - ids)} of {len(subsets)} prompts missing")

if problems:
    print("VALIDATION FAILED:\n  " + "\n  ".join(problems[:50]))
    sys.exit(1)
print("validation passed")
