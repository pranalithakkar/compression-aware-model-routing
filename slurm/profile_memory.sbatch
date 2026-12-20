#!/bin/bash
# Peak-memory experiment for one variant on an exclusive A100 (starts its own vLLM servers):
#   sbatch -J mem-fp16 slurm/profile_memory.sbatch fp16
# Needs SIF and OVERLAY like run_variant.sbatch. Writes results/memory_<variant>.json.
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail

VARIANT=$1; shift
: "${SIF:?set SIF to the Singularity image}" "${OVERLAY:?set OVERLAY to the conda overlay .ext3}"
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
cd "$SLURM_SUBMIT_DIR"

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  source /ext3/env.sh
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.used --format=csv
  python scripts/profile_memory.py --variant $VARIANT $*
"
