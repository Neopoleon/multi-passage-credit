#!/bin/bash
# `make train` on one machine: the seven adapters, one after the other.
set -euo pipefail
PY="${1:-python}"
for job in "C3 0" "C5 0" "C6 0" "C6 1" "C6 2" "C7 0" "C8 0"; do
  set -- $job
  "$PY" -m multipassage_credit.train --condition "$1" --seed "$2"
done
