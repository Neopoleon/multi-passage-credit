#!/bin/bash
# Fetch the question files of the reported runs into the data root and verify them (docs/DATA.md lists their sources and
# licenses). Usage: scripts/fetch_data.sh <release URL or local folder>     (data root: $MULTIPASSAGE_CREDIT_ROOT, default ./runs)
set -euo pipefail
SRC="${1:?give the release URL or a local folder that holds the four files}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
D="${MULTIPASSAGE_CREDIT_ROOT:-$PWD/runs}/data"
mkdir -p "$D"
T="$(mktemp -d "$D/fetch.XXXXXX")"   # files enter the data root only after they verify
trap 'rm -rf "$T"' EXIT
for f in questions.jsonl.gz questions.jsonl.meta.json questions_more.jsonl.gz questions_more.jsonl.meta.json; do
  case "$SRC" in
    http*) curl -fsSL "$SRC/$f" -o "$T/$f" ;;
    *)     cp "$SRC/$f" "$T/$f" ;;
  esac
done
gunzip "$T/questions.jsonl.gz" "$T/questions_more.jsonl.gz"
(cd "$T" && sha256sum -c "$HERE/scripts/data.sha256")
mv "$T"/* "$D/"
