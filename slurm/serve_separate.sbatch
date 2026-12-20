#!/bin/bash
# Routed traffic with ONE GPU PER MODEL: three jobs, one per variant, that find
# each other through a shared rendezvous folder on /scratch. The leader also
# runs the routed client once every server is up, then tells the others to stop.
#
#   RDV=/scratch/$USER/rdv-$(date +%s); mkdir -p $RDV
#   sbatch -J sep-int4  slurm/serve_separate.sbatch worker int4  $RDV
#   sbatch -J sep-small slurm/serve_separate.sbatch worker small $RDV
#   sbatch -J sep-fp16  slurm/serve_separate.sbatch leader fp16  $RDV --repeats 3
#   # (pilot: append --limit 48 --loads 1 8 to the leader line)
#
# Each job logs its own GPU's energy to $RDV/energy_<variant>.csv; afterwards
#   python scripts/attribute_energy.py --rdv $RDV
# cuts every run's window out of those logs. All three jobs must run at the
# same time: if your account can hold fewer GPUs at once, the leader gives up
# after WAIT_MIN minutes (default 45) and writes STOP so the others exit.
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail

ROLE=$1; VARIANT=$2; RDV=$3; shift 3
: "${SIF:?set SIF}" "${OVERLAY:?set OVERLAY}"
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
PLANS=${PLANS:-plans/routing_plans.json}
VARIANTS=${VARIANTS:-"fp16 int4 small"}
WAIT_MIN=${WAIT_MIN:-45}
PORT=$((8000 + RANDOM % 900))
cd "$SLURM_SUBMIT_DIR"; mkdir -p slurm/logs "$RDV"

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  source /ext3/env.sh
  nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
  PIDS=''
  trap 'kill \$PIDS 2>/dev/null || true' EXIT
  python scripts/nvml_logger.py --out '$RDV/energy_$VARIANT.csv' --interval 0.1 & PIDS=\"\$PIDS \$!\"
  vllm serve \$(python scripts/vllm_args.py $VARIANT) --host 0.0.0.0 --port $PORT \
      > slurm/logs/vllm-$VARIANT-sep-\$SLURM_JOB_ID.log 2>&1 & PIDS=\"\$PIDS \$!\"
  python -c 'from carouter.serving import wait_for_server; wait_for_server(\"http://127.0.0.1:$PORT\")'
  IP=\$(hostname -I | awk '{print \$1}')
  echo \"http://\$IP:$PORT\" > '$RDV/$VARIANT.url.tmp' && mv '$RDV/$VARIANT.url.tmp' '$RDV/$VARIANT.url'
  echo \"$VARIANT serving at http://\$IP:$PORT\"
  if [ '$ROLE' = leader ]; then
    deadline=\$((\$(date +%s) + $WAIT_MIN * 60))
    for v in $VARIANTS; do
      while [ ! -f '$RDV/'\$v.url ]; do
        if [ \$(date +%s) -gt \$deadline ]; then
          echo \"gave up waiting for \$v after $WAIT_MIN min (account GPU limit?)\"; touch '$RDV/STOP'; exit 3
        fi
        sleep 10
      done
    done
    URLS=''; for v in $VARIANTS; do URLS=\"\$URLS \$v=\$(cat '$RDV/'\$v.url)\"; done
    echo \"all servers up:\$URLS\"
    sleep 60   # idle window with every server loaded, for idle power from the logs
    python scripts/routed_load.py --plans $PLANS --mode colocated --urls \$URLS --no-energy \
        --idle-seconds 0 --tag separate --out-dir '$RDV/results' $* || true
    touch '$RDV/STOP'
  else
    while [ ! -f '$RDV/STOP' ]; do sleep 10; done
    echo 'STOP seen'
  fi
"
