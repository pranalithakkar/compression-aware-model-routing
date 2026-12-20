#!/bin/bash
# One variant per job on an exclusive A100: start vLLM, then run a measurement script.
#   sbatch -J pilot-int4 slurm/run_variant.sbatch int4 cache --pilot 100
#   sbatch -J cache-int4 slurm/run_variant.sbatch int4 cache
#   sbatch -J audit-int4 slurm/run_variant.sbatch int4 cache --dataset mmlu --pilot 200 --repeats 3 --tag audit
#   sbatch -J sweep-int4 slurm/run_variant.sbatch int4 sweep --levels 1 8 32 64
# Needs SIF and OVERLAY (Singularity image + conda overlay with requirements-gpu.txt installed).
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail

VARIANT=$1; MODE=$2; shift 2
: "${SIF:?set SIF to the Singularity image}" "${OVERLAY:?set OVERLAY to the conda overlay .ext3}"
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
PORT=$((8000 + RANDOM % 1000))
cd "$SLURM_SUBMIT_DIR"

case $MODE in
  cache) SCRIPT=scripts/run_cache.py ;;
  sweep) SCRIPT=scripts/sweep_concurrency.py ;;
  *) echo "mode must be cache or sweep"; exit 2 ;;
esac

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  source /ext3/env.sh
  nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
  vllm serve \$(python scripts/vllm_args.py $VARIANT) --port $PORT > slurm/logs/vllm-$VARIANT-\$SLURM_JOB_ID.log 2>&1 &
  SERVER=\$!
  trap 'kill \$SERVER' EXIT
  python $SCRIPT --variant $VARIANT --base-url http://127.0.0.1:$PORT $*
"
