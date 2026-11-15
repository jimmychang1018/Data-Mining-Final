#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Use Python from the environment already activated by the caller.
# Keep the caller's working directory for relative input/output paths.
python "$PROJECT_DIR/src/analysis/compare_results.py" "$@"
