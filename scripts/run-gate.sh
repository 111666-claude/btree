#!/usr/bin/env bash
# Reproduce the transactional batch acceptance gates for github.com/google/btree.
#
#   bash scripts/run-gate.sh                 # full 5M-key / 500k-op gate
#   bash scripts/run-gate.sh -fill=rand      # random-filled base tree
#   bash scripts/run-gate.sh -n=200000 -m=50000 -runs=1   # quick smoke
#
# The script first runs the package test suite (including the batch
# lifecycle/differential tests), then the standalone four-gate harness.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "== go test =="
go test -count=1 ./...

echo
echo "== four-gate acceptance harness =="
go run ./cmd/btreebatchgate "$@"
