#!/usr/bin/env bash
# Launch one arm of the Logic-OOD-adaptive GRAPHITE experiment as N shards.
#   ./run_logicood_shards.sh <arm> <nshards> [extra args...]
# arm: "adaptive" (3-way objective + KB gate) or "baseline" (stock GRAPHITE).
set -u
ARM="$1"; N="$2"; shift 2
BASE="$(cd "$(dirname "$0")" && pwd)"
# Source lives in code/physical/attack/; its data lives in code/data/physical/.
# CODE is `code/`, two levels up -- the attack modules are invoked as
# `python -m physical.attack.X` from there so their intra-package imports
# resolve.
CODE="$(cd "$BASE/../.." && pwd)"
DATA="$(cd "$CODE/data/physical" && pwd)"
OUT="$DATA/results/logicood_adaptive/$ARM"
mkdir -p "$OUT"
EXTRA=()
[ "$ARM" = "baseline" ] && EXTRA+=(--baseline)
# Run from `code/` so `-m physical.attack.X` resolves via sys.path[0] even where
# the editable install is absent. $OUT is absolute, so the cd is safe.
cd "$CODE"
for i in $(seq 0 $((N-1))); do
  nohup conda run --no-capture-output -n pytorch python \
      -m physical.attack.run_logicood_attack \
      --out "$OUT" --shard "$i" --num-shards "$N" "${EXTRA[@]}" "$@" \
      > "$OUT/shard$i.log" 2>&1 &
  echo $! > "$OUT/shard$i.pid"
  echo "arm=$ARM shard=$i pid=$(cat "$OUT/shard$i.pid")"
done
