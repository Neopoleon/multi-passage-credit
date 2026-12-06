#!/bin/bash
# Build a self-contained code bundle for machines where nothing can be installed: one folder to put first on PYTHONPATH
# (docs/CLUSTER.md). The question files of the data root travel inside it, because compute nodes often have no internet.
# Usage: scripts/pack_bundle.sh        (data root: $MULTIPASSAGE_CREDIT_ROOT, default ./runs; output: $BUNDLE_DIR, default ./dist)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${MULTIPASSAGE_CREDIT_ROOT:-$PWD/runs}"
OUT="${BUNDLE_DIR:-$HERE/dist}/$(date +%y%m%d%H%M%S)"
B="$OUT/multipassage_credit_bundle"
mkdir -p "$B"
rsync -a --exclude __pycache__ "$HERE/src/multipassage_credit" "$B/"
if [ -f "$ROOT/data/questions.jsonl" ]; then
  cp "$ROOT/data/questions.jsonl" "$ROOT/data/questions.jsonl.meta.json" "$B/multipassage_credit/resources/"
  if [ -f "$ROOT/data/questions_more.jsonl" ]; then cp "$ROOT/data/questions_more.jsonl" "$B/multipassage_credit/resources/"; fi
else
  echo "WARNING: $ROOT/data/questions.jsonl is missing (scripts/fetch_data.sh, or python -m multipassage_credit.build_data --stage questions)"
fi
V="$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo uncommitted)"
if [ -n "$(git -C "$HERE" status --porcelain 2>/dev/null)" ]; then V="$V-dirty"; fi
echo "$V" > "$B/multipassage_credit/VERSION"
tar -C "$OUT" --owner=0 --group=0 --numeric-owner -czf "$OUT/multipassage_credit_bundle.tar.gz" multipassage_credit_bundle
echo "bundle: $OUT/multipassage_credit_bundle.tar.gz ($(du -h "$OUT/multipassage_credit_bundle.tar.gz" | cut -f1), code $V)"
echo "sha256: $(sha256sum "$OUT/multipassage_credit_bundle.tar.gz" | cut -d' ' -f1)"
echo "run:    tar -xzf multipassage_credit_bundle.tar.gz, then once per GPU with RANK / LOCAL_RANK / WORLD_SIZE set:"
echo "        PYTHONPATH=\$PWD/multipassage_credit_bundle python -m multipassage_credit.cluster --experiment <name> root=<data root> overrides=configs/paper.yaml"
