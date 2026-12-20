# Runbook: additional research experiments

Reproduction commands for the original experiments. Saved results are included where available.

| | What | Status |
|---|---|---|
| 2 | One GPU per model (vs all three co-located) | code ready: 3 HPC jobs |
| 4 | Stronger routers: MLP, kNN, RouteLLM-style MF (done, CPU); fine-tuned BERT (HPC job); 1.5B confidence cascade (HPC job) | `results/router/baselines__tfidf/` |
| 6 | Load-adaptive routing (pick the policy per load from a calibrated cost model) | done on existing measurements: `results/routed_load/load_adaptive/`; 1 HPC job adds the MiniLM router policies |

## HPC: set up once per shell (from the repo root on /scratch)

```bash
cd /scratch/$USER/compression-aware-routing
export SIF=$(ls -1 /scratch/work/public/singularity/cuda12*.sif | sort -V | tail -1) \
       OVERLAY=/scratch/$USER/env/overlay-25GB-500K.ext3 \
       HF_HOME=/scratch/$USER/hf_cache
```

## Job scheduling (respect the GPU quota)

```bash
# A. MiniLM router policies, co-located (item 6) ~1.5 h. Appends to results/routed_load/runs_colocated.csv
A=$(sbatch --parsable -J rl-minilm --export=ALL,PLANS=plans/routing_plans_v2.json slurm/routed_load.sbatch colocated --repeats 3)
# B. BERT router (item 4) ~20 min
B=$(sbatch --parsable -J bert-router slurm/bert_router.sbatch)
# C. 1.5B token log-probabilities (item 4) ~1 h, starts when B finishes
C=$(sbatch --parsable -J logprobs --dependency=afterany:$B slurm/logprobs.sbatch)
echo $A $B $C; squeue -u $USER
```

## Item 2: one GPU per model (needs 3 GPU jobs at the same time)

Check first: `squeue -u $USER` must show none of your GPU jobs running, and your
account must allow 3 GPUs at once. If only 2 are allowed, the leader gives up after
45 minutes and all three exit cleanly. Use a two-model deployment or wait for a suitable quota.

```bash
RDV=/scratch/$USER/rdv-$(date +%s); mkdir -p $RDV; echo $RDV
sbatch -J sep-int4  slurm/serve_separate.sbatch worker int4  $RDV
sbatch -J sep-small slurm/serve_separate.sbatch worker small $RDV
sbatch -J sep-fp16  slurm/serve_separate.sbatch leader fp16  $RDV --limit 48 --loads 1 8   # pilot
# when it works: new RDV, same three lines, leader with --repeats 3 instead of the pilot flags
python scripts/attribute_energy.py --rdv $RDV --out results/routed_load_separate   # CPU, any node
```

## Save new results separately

```bash
git add -f results/routed_load results/routed_load_separate results/router/bert_router cache/logprobs_small.jsonl
 # Review and commit only verified new results.
```

## Analysis (laptop, needs cache/)

```bash
python scripts/router_baselines.py --tag baselines__minilm --external bert=results/router/bert_router/probs.csv
python scripts/logprob_cascade.py
python scripts/load_adaptive.py --plans plans/routing_plans.json plans/routing_plans_v2.json
python scripts/analyze_routed_load.py --dir results/routed_load_separate
python scripts/load_adaptive.py --runs results/routed_load_separate --out results/routed_load_separate/load_adaptive
```
