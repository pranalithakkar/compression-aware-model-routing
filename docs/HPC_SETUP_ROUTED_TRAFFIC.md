# HPC setup for the routed-traffic experiment

Answers for the follow-up experiment that serves all three variants on one GPU and replays
routed traffic at 1/8/32/64 concurrent requests. The measurement protocol is in `docs/MEASUREMENT_BRIEF.md`.

## Quick answers

| Question | Answer |
|---|---|
| SIF (Singularity image) | Not hard-coded. Each shell picks the newest public CUDA 12 image: `export SIF=$(ls -1 /scratch/work/public/singularity/cuda12*.sif \| sort -V \| tail -1)`. That folder is public, so this works for any account. |
| OVERLAY (.ext3 with the conda env) | Build a personal overlay (section 1). |
| HF_HOME (model weights) | Use a personal model cache; first start downloads about 22 GB (section 2). |
| Partition `c12m85-a100-1` | **A100-SXM4-40GB** (NVML total 40,960 MiB), one GPU per job, driver 610.43.02. |


## 1. Build the overlay (once, about 15 minutes)

Run on a login or OOD shell node, not inside a GPU job:

```bash
mkdir -p /scratch/$USER/env && cd /scratch/$USER/env
cp /scratch/work/public/overlay-fs-ext3/overlay-25GB-500K.ext3.gz .   # if missing: ls /scratch/work/public/overlay-fs-ext3/
gunzip overlay-25GB-500K.ext3.gz
export SIF=$(ls -1 /scratch/work/public/singularity/cuda12*.sif | sort -V | tail -1)
singularity exec --overlay /scratch/$USER/env/overlay-25GB-500K.ext3:rw $SIF /bin/bash
```

Inside the container (the prompt changes to `Singularity>`):

```bash
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p /ext3/miniforge3 && rm Miniforge3-Linux-x86_64.sh
cat > /ext3/env.sh <<'EOF'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:$PATH
EOF
source /ext3/env.sh
pip install "vllm==0.35.0" nvidia-ml-py
pip install -r /scratch/$USER/compression-aware-routing/requirements.txt   # path to your clone
python -c "import vllm, pynvml; print(vllm.__version__)"                    # must print 0.35.0
exit
```

`requirements-gpu.txt` does not pin vLLM, so pin it as above: the cache was measured on 0.35.0.
The sbatch scripts mount the overlay read-only (`:ro`), so several jobs can share it.

## 2. Environment for every new shell

```bash
export SIF=$(ls -1 /scratch/work/public/singularity/cuda12*.sif | sort -V | tail -1) \
       OVERLAY=/scratch/$USER/env/overlay-25GB-500K.ext3 \
       HF_HOME=/scratch/$USER/hf_cache
```

`sbatch` passes these into the job. A job submitted from a shell without them fails in 2-3 s
with `SIF: set SIF to the Singularity image`. Submit from the repo root (the scripts `cd` to the
submit directory), and use `tail -n N` with several log files.

Weights download on first start into `HF_HOME`. `scripts/vllm_args.py` passes the pinned
revisions from `configs/models.yaml`, so you get exactly the measured checkpoints.

## 3. Fitting three models on one 40 GB GPU

| | fp16 (7B) | int4 (7B AWQ) | small (1.5B) | Total |
|---|---|---|---|---|
| Weights | 14.19 GiB | 5.19 GiB | 2.88 GiB | 22.26 GiB |
| KV cache per token | 56 KiB | 56 KiB | 28 KiB | |
| KV, one 4,096-token sequence | 0.22 GiB | 0.22 GiB | 0.11 GiB | |
| KV, 64 concurrent p99 requests (~600 tokens) | ~2.1 GiB | ~2.1 GiB | ~1.0 GiB | |
| **Measured minimum budget** (util) | **0.4085 = 16.1 GiB** | **0.1774 = 7.0 GiB** | **0.1159 = 4.6 GiB** | 27.7 GiB |
| Measured NVML peak at that budget | 16.7 GiB | 7.6 GiB | 5.1 GiB | 29.4 GiB |

vLLM 0.35 counts the budget against 39.52 GiB usable (not 40), so util 0.90 = 35.56 GiB.
The minimum budgets come from `scripts/profile_memory.py` (jobs 78731-78733, same A100 type):
the smallest `--gpu-memory-utilization` that still starts with `max_model_len` 4096 and serves
the heaviest cached request of each dataset, found by binary search (±0.0125 = ±0.5 GiB). They
hold KV for only about one full-length sequence, so add the KV your concurrency needs.

- **Recommended split** (`--gpu-memory-utilization`): fp16 **0.47**, int4 **0.24**, small
  **0.16** (0.87 total, 34.4 GiB of 39.52). Each is the measured minimum + KV for 64 concurrent p99
  requests + 0.5 GiB margin. `scripts/vllm_args.py` accepts an override:
  `vllm serve $(python scripts/vllm_args.py fp16 --gpu-memory-utilization 0.47) --port 8001`.
- **Start servers one at a time**, each after the previous one answers `/v1/models`: each vLLM
  checks free memory when it starts. Start the largest (fp16) first.
- Each server carries ~2.2-2.4 GiB beyond its checkpoint, paid three times when co-located.
  vLLM's breakdown: weights + non-torch 14.46 / 5.54 / 3.19 GiB, peak activation 0.53 GiB,
  CUDA graphs 0.43-0.48 GiB; plus 0.48 GiB of CUDA context.
- Startup briefly needs up to 0.6 GiB more than steady serving (compilation and profiling),
  another reason to start the servers one at a time.
- If a server fails at startup with a KV-cache error, its budget is too small; give it more and
  take it from the variant with the most headroom.

## 4. Keep identical to the cache, so results are comparable

- greedy decoding, `temperature 0`, `top_p 1`, `repetition_penalty 1.0`, seed 0
- `--generation-config vllm` (otherwise Qwen's default repetition penalty 1.05 is applied)
- `max_model_len` 4096; per-dataset `max_new_tokens` from `data/subsets.jsonl`
  (GSM8K 1024, MMLU 32, NQ 64)
- requests through `carouter/serving.py` `stream_chat` (OpenAI chat API, streaming, user turn only)
- an exclusive node (`#SBATCH --exclusive`), so no other process shares the GPU

## 5. Measuring energy with three servers on one GPU

- NVML reports **whole-board** energy. With three servers on one GPU it cannot be attributed to
  a model: report energy per query for the whole routed mix (total energy / requests).
- Measure idle power **with all three loaded** (30 s window after warm-up, as
  `carouter/serving.py` `GPUMeter.idle_power_w` does). Expect it to be above the single-model
  idle of 48-59 W; report it, since it is a real cost of hosting three models.
- The counter updates in ~28 J steps, so per-request readings of short MMLU/NQ requests are
  noisy; aggregate over the whole run at each concurrency level (as
  `scripts/sweep_concurrency.py` does).
- Compare against: the single-variant sweep in `results/batch_sweep_*.csv` (same levels), the
  cache's bs=1 per-prompt cost `energy_est_j`, and the oracle routers in
  `results/cache_stats.json`. Compare a router trained with `none_policy: most_expensive`
  against the **106.6 J/query** oracle (unsolvable prompts go to fp16), not the 89.0 J one.
