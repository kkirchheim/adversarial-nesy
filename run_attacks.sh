#!/usr/bin/env bash
# Runs every attack behind the result tables and figures (264 runs, GPU).
# Pass --no-auto to leave out AutoAttack, by far the slowest.
set -euo pipefail
cd "$(dirname "$0")"
python -m supplementary.feature_squeezing_matrix "$@" | while read -r run; do
    echo "== python -m $run"
    python -m $run
done
