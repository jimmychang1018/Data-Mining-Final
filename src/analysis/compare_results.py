"""Recalculate a detector result and compare against the transcribed paper CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from src.step4.evaluation import evaluate_result, compare_with_paper, write_comparison_report
from src.utils.run_artifacts import run_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.json",
                        help="Configuration for logging; model settings come from the result metadata")
    parser.add_argument("--result", type=Path, required=True, help="Result NPZ with labels/predictions")
    parser.add_argument("--dataset", type=str.upper, choices=["SWAT", "WADI"], required=True)
    parser.add_argument("--paper-csv", type=Path, default=PROJECT_DIR / "docs/paper_table1.csv")
    parser.add_argument("--output-root", "--output-dir", dest="output_root", type=Path,
                        default=PROJECT_DIR / "result",
                        help="Parent directory; each comparison gets a timestamped subfolder")
    parser.add_argument("--data-note", default="Dataset version and preprocessing are unverified.")
    args = parser.parse_args()
    try:
        with run_artifacts(args.output_root, "compare", vars(args)) as output:
            print(f"Recalculating metrics from {args.result}")
            metrics = evaluate_result(args.result)
            # Keep the reference table as it was used for this comparison.
            paper_snapshot = output / "paper_table1.csv"
            paper_snapshot.write_bytes(args.paper_csv.read_bytes())
            comparison = compare_with_paper(metrics, paper_snapshot, args.dataset)
            paths = write_comparison_report(metrics, comparison, output, args.data_note)
            method = metrics["metadata"].get("method", "TOPOMA")
            matching = next(row for row in comparison if row["paper_method"] == method)
            print(json.dumps({"samples": metrics["samples"], f"{method.lower()}_comparison": matching,
                              "comparison_status": "reference_only", "outputs": paths}, indent=2))
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Comparison failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
