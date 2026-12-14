from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import subprocess
from dataclasses import asdict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.step1.data import input_provenance, load_pair, prepare_test, reference_statistics
from src.step4 import binary_metrics
from src.utils.config import load_config, load_logging_config
from src.utils.run_artifacts import print_detection_summary, run_artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TOPOMA or the normal-trained PCA baseline",
        epilog="Report experiments: python -m src.main reproduce --help")
    parser.add_argument("--method", choices=["TOPOMA", "PCA"], default="TOPOMA",
                        help="PCA requires --config configs/pca/config.json")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "config.json",
                        help="Model and preprocessing JSON configuration")
    parser.add_argument("--train", required=True, help="Normal reference data: NPY, NPZ, or CSV")
    parser.add_argument("--test", required=True, help="Test data: NPY, NPZ, or CSV")
    parser.add_argument("--output-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "result",
                        help="Parent directory for a new timestamped experiment folder")
    parser.add_argument("--plots", choices=("full", "timeline", "none"), default="full",
                        help="Figures to generate for this detection run")
    parser.add_argument("--download-demo", action="store_true",
                        help="Download/verify the demo SWaT data and include its output in the log")
    parser.add_argument("--data-key", default=None, help="NPZ measurement key override")
    parser.add_argument("--label-key", default=None, help="NPZ label key override")
    parser.add_argument("--limit", type=int, default=None, help="Optional test-row limit")
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    with run_artifacts(args.output_root, "detect", vars(args)) as folder:
        summary = run_experiment(args, folder)
        print_detection_summary(summary)
        return summary


def run_experiment(args: argparse.Namespace, folder: Path) -> dict[str, object]:
    if getattr(args, "method", "TOPOMA") == "PCA":
        if args.download_demo:
            raise ValueError("For PCA download data first using script/download_data.sh")
        from src.PCS.run import run_experiment as run_pca_experiment
        return run_pca_experiment(args, folder)
    detector, downsample = load_config(args.config)
    logging_config = load_logging_config(args.config)
    snapshot = {"model": asdict(detector), "preprocessing": {"downsample": downsample},
                "logging": logging_config}
    (folder / "config.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    if args.download_demo:
        script = Path(__file__).resolve().parents[1] / "script/download_data.sh"
        print("Downloading/verifying demo data...")
        with subprocess.Popen(["bash", str(script)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end="")
            code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, ["bash", str(script)])
    print("Loading train/test data...")
    reference, stream = load_pair(args.train, args.test, data_key=getattr(args, "data_key", None),
                                  label_key=getattr(args, "label_key", None))
    train, test, labels = reference.values, stream.values, stream.labels
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        test = test[: args.limit]
        labels = labels[: args.limit] if labels is not None else None

    mean, scale = reference_statistics(train)
    windows, truth = prepare_test(test, labels, mean, scale, downsample)
    print(f"Prepared train={train.shape}, test={windows.shape}; starting TOPOMA")
    result = detector.detect(windows)
    output = folder / "detection.npz"
    payload: dict[str, np.ndarray] = {
        "predictions": result.predictions,
        "scores": result.scores,
        "thresholds": result.thresholds,
        "mean": mean,
        "scale": scale,
    }
    summary: dict[str, object] = {
        "label_key": stream.label_key, "data_key": getattr(args, "data_key", None),
        "method": "TOPOMA",
        "output": str(output),
        "run_dir": str(folder),
        "log_path": str(folder / logging_config["log_dir"] / "detect.log"),
        "samples": int(windows.shape[0]),
        "sensors": int(windows.shape[1]),
        "anomalies_detected": int(result.predictions.sum()),
        "config": asdict(detector),
        "downsample": downsample,
        "config_path": str(Path(args.config).resolve()),
        "train_path": str(Path(args.train).resolve()),
        "test_path": str(Path(args.test).resolve()),
        "train_samples": int(train.shape[0]),
        "test_samples_before_downsample": int(test.shape[0]),
        "test_dropped_tail": int(test.shape[0] % downsample),
    }
    summary.update(input_provenance(args.train, args.test))
    payload.update(stream.window_timestamps(len(windows), downsample))
    if truth is not None:
        payload["labels"] = truth
        summary["metrics"] = binary_metrics(truth, result.predictions)
    np.savez_compressed(output, **payload)
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    from src.plot.artifacts import generate_run_plots
    summary["plots_dir"] = generate_run_plots(output, mode=getattr(args, "plots", "full"))
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    if sys.argv[1:2] == ["reproduce"]:
        from src.experiments.reproduce import main as reproduce
        reproduce(sys.argv[2:])
        return
    args = build_parser().parse_args()
    try:
        run(args)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Experiment failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
