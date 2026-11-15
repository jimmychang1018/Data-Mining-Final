#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
# Use Python from the environment already activated by the caller.
# Small matrix solves are faster without large BLAS thread pools.
export OPENBLAS_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
# Model and preprocessing settings are read exclusively from config.json.
python -m src.step1.swat
python -m src.main \
    --train data/SWaT/official_v0/train.npy \
    --test data/SWaT/official_v0/test.npz \
    --config "$PROJECT_DIR/config.json" \
    "$@"
