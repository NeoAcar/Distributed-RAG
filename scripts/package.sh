#!/usr/bin/env bash
# Use an allowlist. The workspace also contains unrelated personal files.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
archive=distributed-ivf-rag.zip
zip -q "$stage/$archive" README.md REPRODUCE.md assets/readme/* CLOUD.md PROJECT_GUIDE.{html,md} PROJECT_NOTES.md \
    REPORT.{html,pdf} SLIDES.{html,pdf} PRESENTATION.html Cargo.{toml,lock} requirements*.txt \
    pytest.ini .gitignore spark/*.scala src/*.rs embedding/Cargo.{toml,lock} embedding/src/*.rs distrag/*.py scripts/*.{sh,py,html,cjs} tests/*.py
find results -type f \( -name '*.csv' -o -name '*.json' -o -name 'environment.txt' \) -print | sort | zip -q "$stage/$archive" -@
unzip -tq "$stage/$archive"
mv "$stage/$archive" "dist/$archive"
