#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export OPENBLAS_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
for arg in "$@"; do
    case "$arg" in
        -h|--help) exec python -m src.main --help ;;
    esac
done
python -m src.step1.swat
python -m src.main \
    --train data/SWaT/official_v0/train.npy \
    --test data/SWaT/official_v0/test.npz \
    --config "$PROJECT_DIR/config.json" \
    "$@"
