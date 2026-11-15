"""Run our PCA baseline; optionally invoke the existing compare_results.sh."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import sklearn

from src.utils.run_artifacts import run_artifacts
from src.step1 import load_array
from src.step4 import binary_metrics
from .config import load_pca_config
from .data import prepare_pca_data
from .detector import PCAAnomalyDetector

ROOT = Path(__file__).resolve().parents[2]
BASELINE_NOTE = (
    "Own PCA-SPE baseline, not the paper's exact PCA implementation. "
    "Normal train chronological prefix fits PCA/scaling; suffix calibrates a fixed threshold. "
    "Calibration and test use the same median/mode downsampling factor. "
    "No test-label tuning or point adjustment. TOPOMA Table 1 imports PCA numbers from GDN; "
    "the PCA hyperparameters, scoring and threshold protocol are not specified there. "
    "Default SWaT input is the official full-resolution v0 cache; test/calibration use row blocks. "
    "Custom input provenance and timestamps must be checked separately. "
    "WADI input uses the previously documented mirror/missing-value policy; upstream filling "
    "used the original normal training dataset, before this PCA split."
)


def run_experiment(args: argparse.Namespace, folder: Path) -> dict:
    """Return summary; write detection/model/calibration artifacts into a fresh run folder."""
    model_config, factor, config = load_pca_config(args.config)
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Effective PCA config: " + json.dumps(config))
    train, train_labels = load_array(args.train, data_key=getattr(args, "data_key", None))
    if train_labels is not None and np.any(train_labels):
        raise ValueError("PCA expects an all-normal reference training dataset")
    test, labels = load_array(args.test, data_key=getattr(args, "data_key", None),
                              label_key=getattr(args, "label_key", None))
    limit = getattr(args, "limit", None)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        test = test[:limit]
        labels = labels[:limit] if labels is not None else None
    prepared = prepare_pca_data(train, test, labels, model_config.calibration_fraction, factor)
    print(f"PCA fit={prepared.fit.shape}, calibration={prepared.calibration.shape}, test={prepared.test.shape}")
    detector = PCAAnomalyDetector(model_config).fit(prepared.fit, prepared.calibration)
    print(f"PCA components={detector.pca.n_components_}, threshold={detector.threshold:.9g}")
    result = detector.detect(prepared.test)
    payload = dict(predictions=result.predictions, scores=result.scores, thresholds=result.thresholds,
                   mean=prepared.mean, scale=prepared.scale)
    if prepared.labels is not None:
        payload["labels"] = prepared.labels
    output = folder / "detection.npz"
    np.savez_compressed(output, **payload)
    # Plain arrays: model can be inspected/reconstructed without loading pickle.
    np.savez_compressed(folder / "model.npz", components=detector.pca.components_,
                        pca_mean=detector.pca.mean_, mean=prepared.mean, scale=prepared.scale,
                        explained_variance=detector.pca.explained_variance_,
                        explained_variance_ratio=detector.pca.explained_variance_ratio_,
                        threshold=np.array(detector.threshold))
    np.savez_compressed(folder / "calibration.npz", scores=detector.calibration_scores)
    summary = {
        "method": "PCA", "variant": "SPE reconstruction error, held-out normal quantile",
        "dataset": getattr(args, "dataset", None), "output": str(output), "run_dir": str(folder),
        "log_path": str(folder / config["logging"]["log_dir"] / "detect.log"),
        "config": asdict(model_config), "config_path": str(Path(args.config).resolve()),
        "downsample": factor, "train_path": str(Path(args.train).resolve()),
        "test_path": str(Path(args.test).resolve()), "samples": len(prepared.test),
        "sensors": prepared.test.shape[1], "anomalies_detected": int(result.predictions.sum()),
        "split_index": prepared.split_index, "normal_input_rows": len(train),
        "fit_rows": len(prepared.fit), "calibration_rows": len(prepared.calibration),
        "calibration_dropped_tail": (len(train)-prepared.split_index) % factor,
        "test_dropped_tail": len(test) % factor, "components_retained": int(detector.pca.n_components_),
        "explained_variance_ratio_sum": float(detector.pca.explained_variance_ratio_.sum()),
        "threshold": detector.threshold,
        "calibration_alarm_fraction": float((detector.calibration_scores > detector.threshold).mean()),
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "data_note": BASELINE_NOTE, "comparison_status": "reference_only",
    }
    if prepared.labels is not None:
        summary["metrics"] = binary_metrics(prepared.labels, result.predictions)
    source_manifest = Path(args.test).parent / "preprocessing.json"
    if source_manifest.exists() and Path(args.train).resolve().parent == Path(args.test).resolve().parent:
        summary["input_preprocessing"] = json.loads(source_manifest.read_text(encoding="utf-8"))
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    from src.plot.artifacts import generate_run_plots
    summary["plots_dir"] = generate_run_plots(output)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["SWaT", "WADI"], required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pca/config.json")
    parser.add_argument("--output-root", type=Path, default=ROOT / "result")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    data_folder = ROOT / "data" / args.dataset
    if args.dataset == "SWaT":
        data_folder = data_folder / "official_v0"
    args.train = args.train or data_folder / "train.npy"
    args.test = args.test or data_folder / "test.npz"
    try:
        with run_artifacts(args.output_root, "detect", vars(args)) as folder:
            summary = run_experiment(args, folder)
        if args.compare:
            subprocess.run(["bash", str(ROOT / "script/compare_results.sh"),
                            "--result", summary["output"], "--dataset", args.dataset,
                            "--config", str(args.config), "--output-root", str(args.output_root),
                            "--data-note", BASELINE_NOTE], check=True)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"PCA experiment failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
