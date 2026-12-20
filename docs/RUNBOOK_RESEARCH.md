# Runbook: GPU experiments for the research extension

Reproduction instructions for the original routed-load and cascade experiments. See `docs/RESEARCH_RESULTS.md` for saved results.

| Experiment | Where | Why there | Time |
|---|---|---|---|
| A. Real routed traffic under load | NYU HPC (exclusive A100) | energy must be measured on an unshared GPU | pilot ~20 min; full ~1.5 h (4 jobs) |
| B. Token log-probabilities of `small` | CIMS CUDA machine (or HPC) | accuracy only; a shared GPU is fine | ~1–2 h for 4,500 prompts |

## A. Real routed traffic (validates "routing savings vanish under load")

The plan file `plans/routing_plans.json` is committed. It holds 384 test-split
prompts and 28 (policy, load) runs, built by `scripts/make_routing_plans.py`
from the cache. There are two deployments:

- **solo:** one model alone on the GPU, running `always_<model>`.
- **colocated:** all three models on one GPU, running oracle, task_rule,
  router_blind and router_aware.

```bash
# On the HPC login node, from the repository root.
# Set SIF, OVERLAY and HF_HOME as in docs/HPC_SETUP_ROUTED_TRAFFIC.md.

# 1) PILOT first (48 prompts, loads 1 and 8), to check servers start and fit in memory
sbatch -J rl-pilot-solo  slurm/routed_load.sbatch solo int4 --limit 48 --loads 1 8 --out-dir results/routed_load_pilot
sbatch -J rl-pilot-colo  slurm/routed_load.sbatch colocated --limit 48 --loads 1 8 --out-dir results/routed_load_pilot
#    check: slurm/logs/rl-pilot-*.out end with "done ->", n_failed = 0,
#    and the "memory.used" line shows all three servers loaded.

# 2) FULL runs (3 repeats each, for error bars)
for v in fp16 int4 small; do sbatch -J rl-solo-$v slurm/routed_load.sbatch solo $v --repeats 3; done
sbatch -J rl-colocated slurm/routed_load.sbatch colocated --repeats 3

# 3) analyze (CPU, anywhere)
python scripts/analyze_routed_load.py --dir results/routed_load
 # Save any new results under a separate output directory.
```

**If the co-located job runs out of memory** (vLLM error in
`slurm/logs/vllm-*-colo-*.log`), check `memory.total` at the top of the job
log:

- **80 GB GPU:** use `FP16_UTIL=0.40 INT4_UTIL=0.25 SMALL_UTIL=0.20`.
- **40 GB GPU:** try `FP16_UTIL=0.52 INT4_UTIL=0.21 SMALL_UTIL=0.13`.

Pass these as `sbatch --export=ALL,FP16_UTIL=...,INT4_UTIL=...,SMALL_UTIL=... ...`.
On 40 GB the fp16 server has only about 3 GB of KV cache, so at 64
concurrent requests it may queue. That is a real cost of co-location, so
note it in the write-up.

**What the result means:** `analyze_routed_load.py` prints each routed
policy's energy divided by the best single model's (at matched accuracy) at
every load.

- **Ratios above 1 at loads ≥ 8:** the simulation is confirmed with
  measurements. That's the paper's main claim.
- **Ratios below 1:** co-location changes the picture. Equally important to
  report.

## B. Log-probabilities for a confidence cascade (CIMS)

```bash
ssh <cims-cuda-host>; cd compression-aware-routing
source .venv/bin/activate && pip install -r requirements-gpu.txt
export HF_HOME=/scratch/$USER/hf_cache   # or another large disk
nvidia-smi                                # pick a GPU with free memory: CUDA_VISIBLE_DEVICES=<i>
vllm serve $(python scripts/vllm_args.py small --gpu-memory-utilization 0.5) --port 8000 > vllm_small.log 2>&1 &
python scripts/run_logprobs.py --variant small --url http://127.0.0.1:8000 --limit 60   # quick check
python scripts/run_logprobs.py --variant small --url http://127.0.0.1:8000             # full (resumes)
python scripts/logprob_cascade.py                                                      # analysis (CPU)
 # Retain new outputs separately from the historical results.
```

`logprob_cascade.py` also reports how often small's text matches the A100
cache. Greedy decoding on a different GPU can differ slightly, so the cascade
re-scores small's live answers.

## Tests (no GPU)
`pytest -q` runs every GPU script against fake vLLM servers (`tests/fake_vllm.py`).
