#!/bin/bash
# While the eight LPT workers are up, encode and generate locally on CPU.
# TUNNEL is a foreground SSH wrapper accepting -L options for the coordinator.
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1
tmp=$(mktemp -d)
args=()
addresses=()
for ((i=1;i<=8;i++));do
  addresses+=("127.0.0.1:$((19480+i))")
  args+=(-L "127.0.0.1:$((19480+i)):10.83.0.$((10+i)):19141")
done
"$CONNECT" 0 'cat /srv/ivf/artifacts/frozen/lpt8/routing.npz' >"$tmp/routing.npz"
"$TUNNEL" "${args[@]}" &
pid=$!
cleanup() {
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  rm -rf "$tmp"
}
trap cleanup EXIT
sleep 3
kill -0 "$pid"
question=${1:-What is the effect of salt on the boiling point of water?}
"${PYTHON:-.venv/bin/python}" -m distrag.demo "$tmp" "$question" --data data --addresses "${addresses[@]}"
