#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export OPENBLAS_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
# Prepared datasets required; use existing download/prepare scripts first.
# Use the caller's Python environment; do not activate Conda here.
python -m src.PCS.run --compare "$@"
