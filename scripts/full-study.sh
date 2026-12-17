#!/usr/bin/env bash
# Stream the same blocks serially and across eight Rust loopback processes.
set -euo pipefail
bin=${BINARY:-target/release/distrag}
data=${1:-data}
root=${2:-artifacts/compact}
out=${3:-results/rust-full}
mkdir -p "$out"
tmp=$(mktemp -d)
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done
  rm -rf "$tmp"
}
trap cleanup EXIT
ulimit -v 2000000
"$bin" full-bench "$data" "$root" >"$tmp/direct.csv"
ports=()
for ((w=0;w<8;w++)); do
  "$bin" full-worker "$data" "$root" "$w" 8 >"$tmp/$w" &
  pids+=("$!")
  for ((a=0;a<200;a++)); do
    [[ -s "$tmp/$w" ]] && break
    kill -0 "${pids[w]}"
    sleep .05
  done
  read -r port <"$tmp/$w"
  ports+=("$port")
done
"$bin" full-bench "$data" "$root" "${ports[@]}" >"$tmp/tcp8.csv"
for pid in "${pids[@]}"; do wait "$pid"; done
pids=()
diff -u <(cut -d, -f2,4-10,12-13 "$tmp/direct.csv") <(cut -d, -f2,4-10,12-13 "$tmp/tcp8.csv")
cp "$tmp"/{direct,tcp8}.csv "$out/"
echo "Matched serial and eight-worker results at every probe count."
