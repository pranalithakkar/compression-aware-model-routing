#!/bin/bash
# Fine-tune the RouteLLM-style BERT router on one GPU (about 10-20 min).
#   sbatch -J bert-router slurm/bert_router.sbatch            # bert-base-uncased
#   sbatch -J bert-router slurm/bert_router.sbatch --model distilbert-base-uncased --out results/router/distilbert_router/probs.csv
# Needs data/router_labels.csv and data/subsets.jsonl (both in the repo), not the cache.
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
: "${SIF:?set SIF}" "${OVERLAY:?set OVERLAY}"
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
cd "$SLURM_SUBMIT_DIR"; mkdir -p slurm/logs
singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  source /ext3/env.sh
  nvidia-smi --query-gpu=name,memory.total --format=csv
  python scripts/train_bert_router.py $*
"
