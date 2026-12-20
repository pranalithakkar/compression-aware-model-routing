import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carouter.diagnostics import classifier_quality, measure_overhead, routed_outcome
from carouter.embed import TfidfEmbedder
from carouter.labels import cheapest_correct, cost_order
from carouter.router import CheapestLabelRouter, CorrectnessRouter, route_utility

ROOT = Path(__file__).resolve().parent.parent


def toy():
    return pd.DataFrame({
        "dataset": ["a", "a", "b", "b"],
        "correct_fp16": [True, True, False, True], "correct_int4": [True, False, False, True],
        "energy_j_fp16": [10., 10, 10, 10], "energy_j_int4": [6., 6, 6, 6],
    })


def test_cost_order_is_measured_not_assumed():
    assert cost_order(toy(), ["fp16", "int4"], "energy_j") == ["int4", "fp16"]
    d = toy(); d["energy_j_int4"] = 20.0
    assert cost_order(d, ["fp16", "int4"], "energy_j") == ["fp16", "int4"]


def test_cheapest_correct_labels():
    lab, any_ok = cheapest_correct(toy(), ["int4", "fp16"])
    assert list(lab) == ["int4", "fp16", "fp16", "int4"]
    assert list(any_ok) == [True, True, False, True]
    lab2, _ = cheapest_correct(toy(), ["int4", "fp16"], none_policy="cheapest")
    assert lab2.iloc[2] == "int4"


def test_routed_outcome_with_overhead():
    m = routed_outcome(toy(), ["int4", "fp16", "int4", "int4"], ["int4", "fp16"],
                       "energy_j", {"energy_j": 1.0})
    assert m["accuracy"] == 0.75 and m["mean_energy_j"] == (7 + 11 + 7 + 7) / 4
    assert m["frac_int4"] == 0.75


def test_utility_can_prefer_middle_variant():
    Pc = np.array([[0.3, 0.9, 0.95]])
    costs = {"small": 1, "int4": 2, "fp16": 4}
    order = ["small", "int4", "fp16"]
    assert route_utility(order, Pc, costs, 0.2)[0] == "int4"
    assert route_utility(order, Pc, costs, 0.0)[0] == "fp16"
    assert route_utility(order, Pc, costs, 5.0)[0] == "small"


def _signal(n=400):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 5)); y = X[:, 0] > 0
    df = pd.DataFrame({"correct_int4": y, "correct_fp16": np.ones(n, bool)})
    return X, y, df


def test_correctness_router_learns_and_scores():
    X, y, df = _signal()
    r = CorrectnessRouter(["int4", "fp16"]).fit(X, {"int4": y, "fp16": df.correct_fp16})
    assert ((r.route(X, tau=0.5) == "int4") == y).mean() > 0.9
    q = classifier_quality(r, X, df)
    assert q["auc_int4"] > 0.95 and q["auc_fp16"] is None


def test_cheapest_label_router_cumulative_prob():
    X, y, _ = _signal()
    labels = np.where(y, "int4", "fp16")
    r = CheapestLabelRouter(["int4", "fp16"]).fit(X, labels)
    Pc = r.p_correct(X)
    assert np.allclose(Pc[:, -1], 1.0)            # fp16 (last) always "covers"
    assert (r.route(X) == labels).mean() > 0.9


def test_overhead_measured():
    texts = [f"question about item {i} and topic {i % 7}" for i in range(60)]
    emb = TfidfEmbedder(dim=8).fit(texts)
    X = emb.transform(texts)
    r = CorrectnessRouter(["int4", "fp16"]).fit(
        X, {"int4": np.arange(60) % 2 == 0, "fp16": np.ones(60, bool)})
    ov = measure_overhead(emb, r, texts, n=20, power_w=100)
    assert ov["total_ms"] > 0 and ov["energy_j"] > 0 and ov["n"] == 20


def test_end_to_end_synthetic(tmp_path):
    subprocess.run([sys.executable, ROOT / "scripts/make_synthetic_cache.py",
                    "--out-root", tmp_path, "--n", "150"], check=True, capture_output=True)
    cfg = (ROOT / "configs/router.yaml").read_text()
    cfg = (cfg.replace("data/subsets.jsonl", str(tmp_path / "data/subsets.jsonl"))
              .replace("cache_dir: cache", f"cache_dir: {tmp_path / 'cache'}")
              .replace("results_dir: results", f"results_dir: {tmp_path / 'results'}"))
    (tmp_path / "router.yaml").write_text(cfg)
    common = ["--config", tmp_path / "router.yaml", "--variants", "fp16", "int4", "small",
              "--embedder", "tfidf", "--tag", "t"]
    for s in ["train_router.py", "task_shift.py"]:
        subprocess.run([sys.executable, ROOT / "scripts" / s, *common], check=True,
                       capture_output=True)
    out = tmp_path / "results/t"
    for f in ["summary.json", "predictions.csv", "operating_points.csv", "label_stats.csv",
              "val_operating_points.csv", "routers.pkl", "task_shift.csv"]:
        assert (out / f).exists(), f
    import json
    summ = json.loads((out / "summary.json").read_text())
    assert summ["tuned"] and len(summ["selected"]) == 2 * 2 * 3   # routers x policies x tols
    assert summ["n_fit"] + summ["n_val"] == summ["n_train"]
    ts = pd.read_csv(out / "task_shift.csv")
    assert set(ts.condition) == {"in_dist", "shifted"} and ts.held_out.nunique() == 3


def test_tuning_picks_params_and_falls_back():
    from carouter.router import fit_clf
    X, y, _ = _signal()
    m, params = fit_clf(X, y.astype(int), tune=True)
    assert isinstance(params, dict) and "C" in params
    assert (m.predict(X) == y).mean() > 0.9
    y_rare = np.zeros(400, int); y_rare[:2] = 1          # class too small for 3-fold CV
    _, p2 = fit_clf(X, y_rare, tune=True)
    assert p2 == "default"


def test_select_point_uses_tolerance_and_falls_back():
    from carouter.diagnostics import select_point
    pts = [{"accuracy": .80, "mean_energy_j": 10}, {"accuracy": .79, "mean_energy_j": 7},
           {"accuracy": .70, "mean_energy_j": 3}]
    assert select_point(pts, .80, 0.0, "mean_energy_j") == (pts[0], True)
    assert select_point(pts, .80, 0.01, "mean_energy_j") == (pts[1], True)
    assert select_point(pts, .90, 0.01, "mean_energy_j") == (pts[0], False)


def _sweep(tmp_path):
    for v, e in {"a": [100, 20, 10, 8], "b": [50, 15, 9, 7]}.items():
        pd.DataFrame({"batch_size": [1, 8, 32, 64], "energy_per_query_j": e}).to_csv(
            tmp_path / f"batch_sweep_{v}.csv", index=False)
    from carouter.load import SweepCurves
    return SweepCurves(tmp_path, ["a", "b"])


def test_load_ratio_interpolation(tmp_path):
    cur = _sweep(tmp_path)
    assert cur.ratio("a", 1) == 1.0 and abs(cur.ratio("a", 8) - 0.2) < 1e-12
    assert abs(cur.ratio("a", 0.3) - 1.0) < 1e-12          # below range: flat at bs=1
    assert abs(cur.ratio("a", 500) - 0.08) < 1e-12         # above range: flat at bs=64
    r = cur.ratio("a", 4)                                   # log-log between 1 and 8
    assert abs(np.log(r) - np.log(0.2) * np.log(4) / np.log(8)) < 1e-9


def test_splitting_traffic_raises_per_query_cost(tmp_path):
    from carouter.load import mix_costs
    cur = _sweep(tmp_path)
    C1 = np.tile([[100.0, 50.0]], (64, 1))
    all_a, b1 = mix_costs(C1, np.zeros(64, int), ["a", "b"], cur, 64)
    half = np.array([0, 1] * 32)
    split, b2 = mix_costs(C1, half, ["a", "b"], cur, 64)
    assert b1["a"] == 64 and b2["a"] == 32 and b2["b"] == 32
    assert split[half == 0].mean() > all_a.mean()          # a's queries cost more when a sees half the load


def test_routed_load_and_logprobs_against_fake_servers(tmp_path):
    """GPU scripts end to end on CPU: fake vLLM servers, no energy meter."""
    import csv, json as _json
    sys.path.insert(0, str(ROOT / "tests"))
    import fake_vllm
    servers = {v: fake_vllm.start(v, answer="The answer is A.") for v in ["fp16", "int4", "small"]}
    urls = [f"{v}={u}" for v, (_, u) in servers.items()]
    prompts = [{"id": f"mmlu-{i}", "dataset": "mmlu", "prompt": f"q{i}", "reference": "A" if i % 2 else "B",
                "max_new_tokens": 8} for i in range(12)]
    plans = [{"policy": "router_blind", "load": L, "mode": "colocated", "solo_variant": None,
              "assign": {p["id"]: ["fp16", "int4", "small"][i % 3] for i, p in enumerate(prompts)},
              "predicted_full_test": {"mean_cost": 1.0}, "predicted_sample_accuracy": 0.5} for L in (1, 4)]
    plans += [{"policy": "always_int4", "load": 4, "mode": "solo", "solo_variant": "int4",
               "assign": {p["id"]: "int4" for p in prompts},
               "predicted_full_test": {"mean_cost": 1.0}, "predicted_sample_accuracy": 0.5}]
    pf = tmp_path / "plans.json"
    pf.write_text(_json.dumps({"order": ["small", "int4", "fp16"], "prompts": prompts, "plans": plans}))
    common = [sys.executable, ROOT / "scripts/routed_load.py", "--plans", pf, "--no-energy", "--idle-seconds", "0",
              "--cooldown", "0", "--out-dir", tmp_path / "rl"]
    subprocess.run([*common, "--mode", "colocated", "--urls", *urls, "--tag", "co"], check=True, capture_output=True)
    subprocess.run([*common, "--mode", "solo", "--variant", "int4", "--urls", urls[1], "--tag", "solo"],
                   check=True, capture_output=True)
    rows = list(csv.DictReader(open(tmp_path / "rl/runs_co.csv")))
    assert [int(r["load"]) for r in rows] == [1, 4] and all(r["n_failed"] == "0" for r in rows)
    assert abs(float(rows[0]["accuracy"]) - 0.5) < 1e-9                 # half the references are "A"
    reqs = [_json.loads(l) for l in open(tmp_path / "rl/requests_co.jsonl")]
    assert all(r["variant"] == plans[0]["assign"][r["id"]] for r in reqs)
    subprocess.run([sys.executable, ROOT / "scripts/analyze_routed_load.py", "--dir", tmp_path / "rl"],
                   check=True, capture_output=True)
    assert (tmp_path / "rl/routed_load_summary.csv").exists()
    # logprob collector
    sub = tmp_path / "subsets.jsonl"
    sub.write_text("".join(_json.dumps(p) + "\n" for p in prompts))
    subprocess.run([sys.executable, ROOT / "scripts/run_logprobs.py", "--url", servers["small"][1],
                    "--subsets", sub, "--ids-from", "all", "--out", tmp_path / "lp.jsonl"],
                   check=True, capture_output=True)
    lp = [_json.loads(l) for l in open(tmp_path / "lp.jsonl")]
    assert len(lp) == 12 and abs(lp[0]["mean_lp"] + 0.1) < 1e-9


def test_attribute_energy_separate_gpus(tmp_path):
    """Per-GPU energy logs are cut to each run's window; active vs hosted accounting."""
    import json as _json
    rdv = tmp_path / "rdv"; (rdv / "results").mkdir(parents=True)
    t0 = 1_000_000.0
    pd.DataFrame([{"policy": "router_blind", "load": 1, "repeat": 0, "n": 10, "mix_small": 0.0, "mix_int4": 0.5,
                   "mix_fp16": 0.5, "t_start_epoch": t0 + 100, "t_end_epoch": t0 + 110}]).to_csv(
        rdv / "results/runs_separate.csv", index=False)
    for v, p in {"fp16": 300.0, "int4": 200.0, "small": 100.0}.items():
        t = np.arange(t0, t0 + 200, 0.1)
        pd.DataFrame({"time": t, "energy_j": (t - t0) * p, "power_w": p, "mem_mib": 1}).to_csv(
            rdv / f"energy_{v}.csv", index=False)
    subprocess.run([sys.executable, ROOT / "scripts/attribute_energy.py", "--rdv", rdv, "--solo", tmp_path,
                    "--out", tmp_path / "out"], check=True, capture_output=True)
    r = pd.read_csv(tmp_path / "out/runs_separate.csv").iloc[0]
    assert abs(r.energy_per_query_j - (300 + 200) * 10 / 10) < 1e-6          # fp16 + int4 only
    assert abs(r.energy_per_query_hosted_j - 600 * 10 / 10) < 1e-6           # all three GPUs
    assert abs(r.dyn_energy_per_query_j) < 1e-6                              # constant power = idle


def test_load_adaptive_picks_by_load(tmp_path):
    """Adaptive choice switches policy with load and is never worse than the best fixed policy."""
    import json as _json
    prompts = [{"id": f"mmlu-{i}", "dataset": "mmlu"} for i in range(4)]
    def plan(pol, assign, acc):
        return {"policy": pol, "load": 1, "mode": "colocated", "assign": dict(zip([p["id"] for p in prompts], assign)),
                "predicted_full_test": {"accuracy": acc, "mean_cost": 1.0}}
    P = {"order": ["small", "int4", "fp16"], "prompts": prompts,
         "plans": [plan("always_fp16", ["fp16"] * 4, 0.60), plan("always_int4", ["int4"] * 4, 0.58),
                   plan("always_small", ["small"] * 4, 0.40), plan("task_rule", ["int4", "fp16", "fp16", "int4"], 0.595),
                   plan("router_blind", ["small", "fp16", "int4", "fp16"], 0.596)]}
    (tmp_path / "plans.json").write_text(_json.dumps(P))
    cache = tmp_path / "cache"; cache.mkdir()
    for v, e in {"fp16": 100.0, "int4": 50.0, "small": 25.0}.items():
        (cache / f"{v}.jsonl").write_text("".join(_json.dumps({"id": p["id"], "energy_est_j": e}) + "\n" for p in prompts))
    loads = [1, 8, 32, 64]
    solo = {"fp16": [100, 15, 6, 4], "int4": [50, 10, 5, 3.5], "small": [25, 4, 2, 1.5]}
    meas = {"task_rule": [70, 20, 9, 6], "router_blind": [60, 25, 11, 7]}
    rows = [{"policy": f"always_{v}", "load": L, "repeat": 0, "energy_per_query_j": e}
            for v, es in solo.items() for L, e in zip(loads, es)]
    rows += [{"policy": k, "load": L, "repeat": 0, "energy_per_query_j": e} for k, es in meas.items() for L, e in zip(loads, es)]
    runs = tmp_path / "runs"; runs.mkdir(); pd.DataFrame(rows).to_csv(runs / "runs_x.csv", index=False)
    subprocess.run([sys.executable, ROOT / "scripts/load_adaptive.py", "--runs", runs, "--plans", tmp_path / "plans.json",
                    "--cache", cache, "--slack", "0.005", "--margin", "0", "--out", tmp_path / "la"],
                   check=True, capture_output=True)
    s = pd.read_csv(tmp_path / "la/load_adaptive_summary.csv")
    assert (s.adaptive_j <= s.best_fixed_j + 1e-9).all()
    assert "1:router_blind" in s.adaptive_choice.iloc[0] and "64:always_fp16" in s.adaptive_choice.iloc[0]
