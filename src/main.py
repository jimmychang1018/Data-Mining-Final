"""Command-line interface for the chapter-structured TOPOMA implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import subprocess
from dataclasses import asdict

if __package__ in (None, ""):
    # Support both `python src/main.py` and `python -m src.main`.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.step1 import load_array, prepare_data
from src.step4 import binary_metrics
from src.utils.config import load_config, load_logging_config
from src.utils.run_artifacts import run_artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TOPOMA or the normal-trained PCA baseline")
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
    parser.add_argument("--download-demo", action="store_true",
                        help="Download/verify the demo SWaT data and include its output in the log")
    parser.add_argument("--data-key", default=None, help="NPZ measurement key override")
    parser.add_argument("--label-key", default=None, help="NPZ label key override")
    parser.add_argument("--limit", type=int, default=None, help="Optional test-row limit")
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    with run_artifacts(args.output_root, "detect", vars(args)) as folder:
        summary = run_experiment(args, folder)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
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
    print("Effective config: " + json.dumps(snapshot))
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
    train, _ = load_array(args.train, data_key=args.data_key)
    test, labels = load_array(
        args.test, data_key=args.data_key, label_key=args.label_key
    )
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        test = test[: args.limit]
        labels = labels[: args.limit] if labels is not None else None

    prepared = prepare_data(train, test, labels, downsample=downsample)
    print(f"Prepared train={prepared.train.shape}, test={prepared.test.shape}; starting TOPOMA")
    result = detector.detect(prepared.test)
    output = folder / "detection.npz"
    payload: dict[str, np.ndarray] = {
        "predictions": result.predictions,
        "scores": result.scores,
        "thresholds": result.thresholds,
        "mean": prepared.mean,
        "scale": prepared.scale,
    }
    summary: dict[str, object] = {
        "method": "TOPOMA",
        "output": str(output),
        "run_dir": str(folder),
        "log_path": str(folder / logging_config["log_dir"] / "detect.log"),
        "samples": int(prepared.test.shape[0]),
        "sensors": int(prepared.test.shape[1]),
        "anomalies_detected": int(result.predictions.sum()),
        "config": asdict(detector),
        "downsample": downsample,
        "config_path": str(Path(args.config).resolve()),
        "train_path": str(args.train),
        "test_path": str(args.test),
        "train_samples": int(train.shape[0]),
        "test_samples_before_downsample": int(test.shape[0]),
        "test_dropped_tail": int(test.shape[0] % downsample),
    }
    source_manifest = Path(args.test).parent / "preprocessing.json"
    if source_manifest.exists() and Path(args.train).resolve().parent == Path(args.test).resolve().parent:
        summary["input_preprocessing"] = json.loads(source_manifest.read_text(encoding="utf-8"))
    if prepared.labels is not None:
        payload["labels"] = prepared.labels
        summary["metrics"] = binary_metrics(prepared.labels, result.predictions)
    np.savez_compressed(output, **payload)
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    from src.plot.artifacts import generate_run_plots
    summary["plots_dir"] = generate_run_plots(output)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(args)
    except (Exception, KeyboardInterrupt) as exc:
        # Also show errors that occur before the per-run logger can be created.
        print(f"Experiment failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

