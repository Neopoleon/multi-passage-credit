#!/bin/bash
# Start the multi-GPU entry once per GPU of this machine (docs/CLUSTER.md). Logs: $LOG_DIR/<experiment>.rank<r>.log,
# continued by a later launch of the same experiment; each launch starts with a "[launch]" line, and the summary shows
# only the lines of this launch.
# Usage: scripts/launch_local.sh <experiment> <number of GPUs> [key=value ...]
#   e.g. scripts/launch_local.sh dry 2 overrides=configs/paper.yaml root=runs/dry
set -euo pipefail
usage() { echo "usage: scripts/launch_local.sh <experiment> <number of GPUs> [key=value ...]" >&2; exit 2; }
[ "$#" -ge 2 ] || usage
EXP="$1"; N="$2"; shift 2
case "$N" in ''|*[!0-9]*) usage ;; esac
N=$((10#$N))
[ "$N" -ge 1 ] || usage
PY="${PY:-python}"
LOG="${LOG_DIR:-logs}"
mkdir -p "$LOG"
# Rank r computes on visible GPU r. One rank without a GPU is allowed: some experiments (rebuild) need none.
if [ "$N" -gt 1 ]; then
  GPUS="$("$PY" -c 'import torch; print(torch.cuda.device_count())')"
  if [ "$N" -gt "$GPUS" ]; then
    echo "launch_local.sh: $N GPUs asked for, $GPUS visible" >&2
    exit 1
  fi
fi
# The entry names its failure file after the job id. Every launch is its own job, so that the failure file of an earlier
# launch does not stop this one.
export SLURM_JOB_ID="${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}"
PIDS=()
for R in $(seq 0 $((N - 1))); do   # a killed rank may leave a line without its newline: the separator starts a line of its own
  { [ ! -s "$LOG/$EXP.rank$R.log" ] || echo; echo "[launch] $(date '+%F %T') job $SLURM_JOB_ID"; } >> "$LOG/$EXP.rank$R.log"
done
since_launch() { tail -n "+$(grep -n '^\[launch\]' "$1" | tail -n 1 | cut -d: -f1)" "$1"; }   # the lines of this launch
stop() { kill $(jobs -p) 2>/dev/null || true; wait; }
trap 'stop; exit 130' INT   # stopping the launcher stops its ranks
trap 'stop; exit 143' TERM
for R in $(seq 0 $((N - 1))); do
  RANK="$R" LOCAL_RANK="$R" WORLD_SIZE="$N" PYTHONUNBUFFERED=1 "$PY" -m multipassage_credit.cluster --experiment "$EXP" "$@" \
    >> "$LOG/$EXP.rank$R.log" 2>&1 &
  PIDS+=($!)
done
# Wait for the ranks. As soon as one fails, stop the others: a rank killed by a signal writes no failure file, and the
# remaining ranks would wait for it at the next barrier for ever.
FAILED=()
RUNNING=$N
while [ "$RUNNING" -gt 0 ] && [ "${#FAILED[@]}" -eq 0 ]; do
  sleep 1
  for R in "${!PIDS[@]}"; do
    if [ -n "${PIDS[$R]}" ] && ! kill -0 "${PIDS[$R]}" 2>/dev/null; then
      wait "${PIDS[$R]}" || FAILED+=("$R")
      PIDS[$R]=""
      RUNNING=$((RUNNING - 1))
    fi
  done
done
stop
since_launch "$LOG/$EXP.rank0.log" | grep -E "^\[[a-z_]+\]" | tail -n 40 || true
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "launch_local.sh: rank ${FAILED[*]} failed; the end of $LOG/$EXP.rank${FAILED[0]}.log:" >&2
  since_launch "$LOG/$EXP.rank${FAILED[0]}.log" | tail -n 20 >&2
  exit 1
fi
