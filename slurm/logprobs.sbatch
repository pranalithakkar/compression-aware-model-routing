#!/bin/bash
# Token log-probabilities of the 1.5B model on the router's 4,500 test prompts,
# for the confidence cascade (scripts/logprob_cascade.py). Accuracy only, no energy.
#   sbatch -J logprobs slurm/logprobs.sbatch
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
: "${SIF:?set SIF}" "${OVERLAY:?set OVERLAY}"
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
PORT=$((8000 + RANDOM % 900))
cd "$SLURM_SUBMIT_DIR"; mkdir -p slurm/logs cache
singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  source /ext3/env.sh
  PIDS=''
  trap 'kill \$PIDS 2>/dev/null || true' EXIT
  vllm serve \$(python scripts/vllm_args.py small) --port $PORT > slurm/logs/vllm-small-logprobs-\$SLURM_JOB_ID.log 2>&1 & PIDS=\$!
  python -c 'from carouter.serving import wait_for_server; wait_for_server(\"http://127.0.0.1:$PORT\")'
  python scripts/run_logprobs.py --variant small --url http://127.0.0.1:$PORT --workers 32 $*
"
