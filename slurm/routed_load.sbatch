#!/bin/bash
# Real routed-traffic experiment on one exclusive A100 (see scripts/routed_load.py).
#
#   # single-model baselines: one variant alone on the GPU (3 jobs)
#   sbatch -J rl-solo-fp16  slurm/routed_load.sbatch solo fp16
#   sbatch -J rl-solo-int4  slurm/routed_load.sbatch solo int4
#   sbatch -J rl-solo-small slurm/routed_load.sbatch solo small
#   # routed policies: all three variants co-located on the same GPU (1 job)
#   sbatch -J rl-colocated  slurm/routed_load.sbatch colocated
#   # pilot: append --limit 48 --loads 1 8 to any of the above
#
# Extra arguments after the mode (and variant) go to routed_load.py.
# Needs SIF and OVERLAY like slurm/run_variant.sbatch. Memory split for
# co-location (fraction of GPU memory per server) can be overridden:
#   FP16_UTIL=0.50 INT4_UTIL=0.22 SMALL_UTIL=0.15   (A100-40GB defaults)
#   FP16_UTIL=0.40 INT4_UTIL=0.25 SMALL_UTIL=0.20   (suggested for A100-80GB)
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail

MODE=$1; shift
: "${SIF:?set SIF to the Singularity image}" "${OVERLAY:?set OVERLAY to the conda overlay .ext3}"
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
PLANS=${PLANS:-plans/routing_plans.json}
FP16_UTIL=${FP16_UTIL:-0.50}; INT4_UTIL=${INT4_UTIL:-0.22}; SMALL_UTIL=${SMALL_UTIL:-0.15}
BASE=$((8000 + RANDOM % 900))
cd "$SLURM_SUBMIT_DIR"; mkdir -p slurm/logs

if [ "$MODE" = solo ]; then
  VARIANT=$1; shift
  SERVE="vllm serve \$(python scripts/vllm_args.py $VARIANT) --port $BASE > slurm/logs/vllm-$VARIANT-\$SLURM_JOB_ID.log 2>&1 &"
  WAIT="python -c 'from carouter.serving import wait_for_server; wait_for_server(\"http://127.0.0.1:$BASE\")'"
  RUN="python scripts/routed_load.py --plans $PLANS --mode solo --variant $VARIANT --urls $VARIANT=http://127.0.0.1:$BASE --tag solo_$VARIANT $*"
  CMDS="$SERVE PIDS=\$!; $WAIT; $RUN"
elif [ "$MODE" = colocated ]; then
  CMDS=""; URLS=""; i=1
  # Start servers one at a time: vLLM sizes its memory pool from what is free at startup.
  for spec in "fp16:$FP16_UTIL" "int4:$INT4_UTIL" "small:$SMALL_UTIL"; do
    V=${spec%%:*}; U=${spec##*:}; P=$((BASE + i)); i=$((i + 1))
    CMDS+="vllm serve \$(python scripts/vllm_args.py $V --gpu-memory-utilization $U) --port $P > slurm/logs/vllm-$V-colo-\$SLURM_JOB_ID.log 2>&1 & PIDS=\"\${PIDS:-} \$!\"; "
    CMDS+="python -c 'from carouter.serving import wait_for_server; wait_for_server(\"http://127.0.0.1:$P\")'; "
    URLS+="$V=http://127.0.0.1:$P "
  done
  CMDS+="nvidia-smi --query-gpu=memory.used,memory.total --format=csv; "
  CMDS+="python scripts/routed_load.py --plans $PLANS --mode colocated --urls $URLS --tag colocated $*"
else
  echo "mode must be solo or colocated"; exit 2
fi

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  source /ext3/env.sh
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
  PIDS=''
  trap 'kill \$PIDS 2>/dev/null || true' EXIT
  $CMDS
"
