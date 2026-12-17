#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
for mode in release debug; do
  bin="embedding/target/$mode/distrag-embed"
  if [[ -x "$bin" ]]; then exec "$bin" status; fi
done
cargo run --quiet --locked --release --manifest-path embedding/Cargo.toml -- status
