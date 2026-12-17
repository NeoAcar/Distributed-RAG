#!/usr/bin/env bash
# Benchmark a frozen, single-owner index in-process and on localhost.
set -euo pipefail
bin=${BINARY:-target/release/distrag}
source_index=${1:-artifacts/pilot}
reference=${2:-data/pilot/truth.npz}
out=${3:-results/rust-loopback}
work=${4:-artifacts/rust}
mkdir -p "$out" "$work"
tmp=$(mktemp -d)
pids=()
shutdown_workers() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done
  pids=()
}
trap 'shutdown_workers; rm -rf "$tmp"' EXIT
"$bin" bench "$source_index" "$reference" >"$out/direct.csv"
for p in 1 2 4 8; do
  root="$work/p$p"
  if ((p==1)); then root="$source_index"
  elif [[ ! -e "$root/routing.npz" ]]; then "$bin" pack "$source_index" "$root" "$p"
  fi
  hosts=()
  for ((i=0;i<p;i++)); do
    : > "$tmp/$p-$i"
    "$bin" serve "$root" "$i" 127.0.0.1:0 > "$tmp/$p-$i" &
    pids+=("$!")
  done
  for ((i=0;i<p;i++)); do
    for ((attempt=0;attempt<1200;attempt++)); do
      grep -q '^READY ' "$tmp/$p-$i" && break
      kill -0 "${pids[i]}" || exit 1
      sleep .1
    done
    read -r ready port size <"$tmp/$p-$i"
    [[ $ready = READY ]]
    hosts+=("127.0.0.1:$port")
  done
  "$bin" bench "$root" "$reference" "${hosts[@]}" >"$out/tcp$p.csv"
  diff -u <(cut -d, -f2,4-7,11,13 "$out/direct.csv") <(cut -d, -f2,4-7,11,13 "$out/tcp$p.csv")
  shutdown_workers
  echo "Matched direct search with $p workers"
done
