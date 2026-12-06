#!/bin/bash
# `make label` on one machine: labeling for both models on all splits (runs, judge, labels + checks).
set -euo pipefail
PY="${1:-python}"
PAIRS=""
for m in main observer; do
  for s in train val test; do
    "$PY" -m multipassage_credit.label --stage runs --name "$m" --split "$s"
    PAIRS="$PAIRS,$m:$s"
  done
done
"$PY" -m multipassage_credit.label --stage judge --pairs "${PAIRS#,}"
for m in main observer; do
  for s in train val test; do
    "$PY" -m multipassage_credit.label --stage labels --name "$m" --split "$s"
  done
done
