#!/bin/bash
# Replay the cloud model with one block in RAM. This measures no RPCs.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=artifacts/cloud-mirror
if [[ ! -s "$root/routing.npz" ]]; then
 target/release/distrag mirror artifacts/fit/spark8.f32 artifacts/fit/assign-8.u16 results/full-cloud/freeze.json "$root"
fi
question=${1:-What is the effect of salt on the boiling point of water?}
"${PYTHON:-.venv/bin/python}" -m distrag.demo "$root" "$question" --data data
