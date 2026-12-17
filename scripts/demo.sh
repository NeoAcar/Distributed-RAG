#!/usr/bin/env bash
# Encode and generate on CPU. Two Rust workers on loopback handle the search.
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
root=${ROOT:-artifacts/paired-demo}
data=${DATA:-data/paired}
bin=${BINARY:-target/release/distrag}
python=${PYTHON:-.venv/bin/python}
question=${1:-What is the effect of salt on the boiling point of water?}
tmp=$(mktemp -d)
pids=()
stop_demo() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done
  rm -rf "$tmp"
}
trap stop_demo EXIT
hosts=()
for i in 0 1; do
  : >"$tmp/$i"
  "$bin" serve "$root" "$i" 127.0.0.1:0 >"$tmp/$i" &
  pids+=("$!")
  for ((attempt=0;attempt<600;attempt++)); do
    grep -q '^READY ' "$tmp/$i" && break
    kill -0 "${pids[i]}" || exit 1
    sleep .1
  done
  read -r ready port size <"$tmp/$i"
  [[ $ready = READY ]]
  hosts+=("127.0.0.1:$port")
done
"$python" -m distrag.demo "$root" "$question" --data "$data" --binary "$bin" --addresses "${hosts[@]}"
