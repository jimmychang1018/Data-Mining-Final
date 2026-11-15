"""Run prespecified preprocessing ablations; do not select parameters using labels."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.main import build_parser, run_experiment
from src.utils.run_artifacts import run_artifacts
from src.step1 import load_array, prepare_data
from src.step2 import projection_operator
from src.step4 import binary_metrics
from src.step4.evaluation import compare_with_paper, evaluate_result


def diagnostics(result_path: Path, train_path: str, test_path: str, factor: int,
                epsilon: float, history_size: int) -> dict:
    """Return score/threshold and numerical diagnostics without altering predictions."""
    with np.load(result_path, allow_pickle=False) as archive:
        y, pred = archive["labels"], archive["predictions"]
        scores, thresholds = archive["scores"], archive["thresholds"]
    report = {"normal_score_quantiles": np.quantile(scores[y == 0], [.5, .9, .99]).tolist(),
              "anomaly_score_quantiles": np.quantile(scores[y == 1], [.5, .9, .99]).tolist(),
              "threshold_quantiles": np.quantile(thresholds, [.5, .9, .99]).tolist()}
    # Diagnostic only: how many ground-truth events have at least one detection?
    changes = np.diff(np.r_[0, y, 0].astype(int))
    starts, ends = np.where(changes == 1)[0], np.where(changes == -1)[0]
    report["events_total"] = len(starts)
    report["events_hit"] = sum(bool(pred[start:end].any()) for start, end in zip(starts, ends))
    # Show the effect of the common point-adjusted metric, never use it as paper F1.
    adjusted = pred.copy()
    for start, end in zip(starts, ends):
        if pred[start:end].any():
            adjusted[start:end] = 1
    report["point_adjusted_diagnostic_only"] = binary_metrics(y, adjusted)
    train, _ = load_array(train_path)
    test, labels = load_array(test_path)
    prepared = prepare_data(train, test, labels, downsample=factor)
    # Compare the legacy normal-equation solver to the stable Eq. (2) solver.
    errors, conditions = [], []
    failures = 0
    # Include extreme-value windows, not only uniformly spaced windows.
    peak = int(np.argmax(np.max(np.abs(prepared.test), axis=1)))
    indices = set(np.linspace(1, len(prepared.test)-1, 128, dtype=int))
    indices.update(range(max(1, peak), min(len(prepared.test), peak + history_size + 1)))
    for index in sorted(indices):
        history = prepared.test[max(0, index-history_size):index].T
        gram = history.T @ history + epsilon * np.eye(history.shape[1])
        conditions.append(float(np.linalg.cond(gram)))
        try:
            legacy = history @ np.linalg.solve(gram, history.T)
            errors.append(float(np.linalg.norm(projection_operator(history, epsilon) - legacy)))
        except np.linalg.LinAlgError:
            failures += 1
    report["sampled_history_windows"] = len(indices)
    report["legacy_solver_singular_windows"] = failures
    report["max_legacy_projection_frobenius_error_vs_svd"] = max(errors, default=None)
    max_condition = max(conditions, default=0.)
    # JSON forbids Infinity/NaN; null plus an explicit flag records overflow.
    report["max_regularized_gram_condition"] = max_condition if np.isfinite(max_condition) else None
    report["regularized_gram_has_infinite_condition"] = any(not np.isfinite(x) for x in conditions)
    report["max_absolute_standardized_test_value"] = float(np.max(np.abs(prepared.test)))
    report["constant_train_sensors"] = int((np.std(train, axis=0) == 0).sum())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/analysis/config.json")
    args = parser.parse_args()
    plan = json.loads(args.config.read_text())
    rows = []
    for case in plan["experiments"]:
        print(f"Running {case['name']}", flush=True)
        model = {**plan["model"], **case.get("model_overrides", {})}
        config = {"model": model, "preprocessing": {"downsample": case["downsample"]},
                  "logging": plan["logging"]}
        dataset = case["dataset"]
        data_folder = ROOT / "data" / dataset
        if dataset == "SWaT":
            data_folder = data_folder / "official_v0"
        train_path, test_path = [str(data_folder / name) for name in ("train.npy", "test.npz")]
        with run_artifacts(ROOT / "result", "detect", {"config": args.config, "case": case}) as folder:
            config_path = folder / "config.json"
            config_path.write_text(json.dumps(config, indent=2) + "\n")
            run_args = build_parser().parse_args(["--train", train_path, "--test", test_path,
                                                 "--config", str(config_path)])
            summary = run_experiment(run_args, folder)
            verified = evaluate_result(summary["output"])
            if any(verified[key] != value for key, value in summary["metrics"].items()):
                raise ValueError("Saved detection metrics do not match recomputed predictions")
            diagnostic = diagnostics(Path(summary["output"]), train_path, test_path,
                                     case["downsample"], model["epsilon"], model["history_size"])
            (folder / "diagnostics.json").write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + "\n")
            paper = next(row for row in compare_with_paper(summary["metrics"], ROOT / "docs/paper_table1.csv", dataset)
                         if row["paper_method"] == "TOPOMA")
            row = {"case": case["name"], "dataset": dataset,
                   "downsample": case["downsample"], "epsilon": model["epsilon"],
                   "samples": summary["samples"], **summary["metrics"],
                   "paper_precision": paper["paper_precision"], "paper_recall": paper["paper_recall"],
                   "paper_f1": paper["paper_f1"],
                   "delta_precision": summary["metrics"]["precision"] - paper["paper_precision"],
                   "delta_recall": summary["metrics"]["recall"] - paper["paper_recall"],
                   "delta_f1": paper["delta_f1"],
                   "result_path": summary["output"]}
            rows.append(row)
            print(json.dumps(row, indent=2))
        print(f"{case['name']}: P={row['precision']:.6f}, R={row['recall']:.6f}, F1={row['f1']:.6f}", flush=True)
    with run_artifacts(ROOT / "result", "compare", {"config": args.config, "action": "ablation_summary"}) as folder:
        shutil.copyfile(ROOT / "docs/paper_table1.csv", folder / "paper_table1.csv")
        with (folder / "analysis.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (folder / "config.json").write_text(json.dumps(plan, indent=2) + "\n")
        (folder / "analysis.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(rows, indent=2))
    print(f"Analysis summary: {folder / 'analysis.csv'}")


if __name__ == "__main__":
    main()
