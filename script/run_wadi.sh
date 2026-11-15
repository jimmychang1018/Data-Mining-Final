#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export OPENBLAS_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${TOPOMA_BLAS_THREADS:-1}"
bash script/download_wadi.sh
if [[ ! -f data/WADI/train.npy || ! -f data/WADI/test.npz || ! -f data/WADI/preprocessing.json ]]; then
    python -m src.step1.prepare_wadi
fi
python -m src.main --train data/WADI/train.npy --test data/WADI/test.npz \
    --config configs/wadi/config.json "$@"
