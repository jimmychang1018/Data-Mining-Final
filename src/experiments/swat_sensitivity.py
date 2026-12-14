import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil

import numpy as np

from src.step1.compression import compress_above_bound, normal_upper_bounds
from src.step1.data import downsample_median_mode, load_array, normal_mean_std, prepare_test
from src.step1.swat import validate_reference_versions
from src.step4 import binary_metrics
from src.step4.evaluation import evaluate_result
from src.utils.config import load_config
from src.utils.run_artifacts import run_artifacts

WEIGHTS = (0, .2, .25, .3, .5, .6, .7, 1)
SWEEPS = {
    "history_size": (3, 10),
    "probability": (.05, .2),
    "alpha": (.999, .99999),
    "threshold_alpha": (.999, .99999),
    "downsample": (5, 20),
    "warmup_points": (2, 3000),
}


def cases(model, factor):
    for weight in WEIGHTS:
        yield "anomaly_update_weight", weight, model, factor, weight, 1000
    for group, values in SWEEPS.items():
        for value in values:
            if group == "threshold_alpha":
                candidate = replace(model, alpha_mean=value, alpha_variance=value)
            elif group in ("downsample", "warmup_points"):
                candidate = model
            else:
                candidate = replace(model, **{group: value})
            yield (group, value, candidate,
                   value if group == "downsample" else factor,
                   .5 if group == "warmup_points" else 1,
                   value if group == "warmup_points" else 1000)


def check_saved(path, truth, result):
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(truth, saved["labels"])
        np.testing.assert_array_equal(result.predictions, saved["predictions"])
        for key in ("scores", "thresholds"):
            np.testing.assert_allclose(getattr(result, key), saved[key], rtol=1e-10, atol=1e-10)


def matching_variants(baseline_path, metadata):
    for sidecar in sorted(baseline_path.parent.parent.glob("*/detection.json")):
        run = json.loads(sidecar.read_text(encoding="utf-8"))
        path = sidecar.with_suffix(".npz")
        if (run.get("threshold_update") in ("normal_only", "slow_anomaly")
                and run.get("warmup_points") == 1000
                and run.get("downsample") == metadata["downsample"]
                and run.get("config") == metadata["config"]
                and run.get("input_preprocessing") == metadata["input_preprocessing"]
                and path.is_file()):
            yield run["anomaly_update_weight"], path


def main():
    parser = argparse.ArgumentParser(description="Run paired SWaT v0/v1 sensitivity experiments using a saved TOPOMA baseline.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--v1-dir", type=Path, default=Path("data/SWaT/official_v1"))
    parser.add_argument("--output-root", type=Path, default=Path("result"))
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--latex", action="store_true", help="Also export the full sensitivity report as LaTeX")
    outputs.add_argument("--weights-only", action="store_true",
                        help="Run only the v0/v1 anomaly-weight comparison used in the project report")
    parser.add_argument("--with-compression", action="store_true", help="Compare full updates with and without three-SD logarithmic compression")
    args = parser.parse_args()

    baseline = evaluate_result(args.baseline)
    metadata = baseline["metadata"]
    config = args.baseline.parent / "config.json"
    model, factor = load_config(config)
    v0_meta = metadata.get("input_preprocessing") or {}
    v1_meta = json.loads((args.v1_dir / "preprocessing.json").read_text(encoding="utf-8"))
    if (metadata.get("method") != "TOPOMA" or asdict(model) != metadata["config"]
            or factor != metadata["downsample"] or v0_meta.get("normal_version") != "v0"
            or v1_meta.get("normal_version") != "v1"
            or v0_meta["sensor_names"] != v1_meta["sensor_names"]):
        raise ValueError("Expected a matching official v0 TOPOMA snapshot and v1 cache")
    with np.load(metadata["test_path"]) as v0_test, np.load(args.v1_dir / "test.npz") as v1_test:
        for key in ("x", "y", "timestamps"):
            np.testing.assert_array_equal(v0_test[key], v1_test[key])
    test, labels = load_array(metadata["test_path"])
    if len(test) != metadata["test_samples_before_downsample"]:
        raise ValueError("Expected a full-test v0 baseline")
    train_paths = {"v0": Path(metadata["train_path"]), "v1": args.v1_dir / "train.npy"}
    trains = {version: np.load(path, mmap_mode="r") for version, path in train_paths.items()}
    validate_reference_versions(trains["v0"], trains["v1"])

    fixed = asdict(model)
    anchors = {"anomaly_update_weight": 1, "threshold_alpha": (model.alpha_mean, model.alpha_variance),
               "downsample": factor, "warmup_points": 1000,
               **{key: fixed[key] for key in ("history_size", "probability", "alpha")}}
    old_runs = list(matching_variants(args.baseline, metadata))
    verified = []
    rows = []
    compression_rows = []
    if args.with_compression:
        windows, window_labels = downsample_median_mode(test, labels, factor)
    with run_artifacts(args.output_root, "swat_experiments", {**vars(args), "config": config}) as out:
        shutil.copyfile(config, out / "config.json")
        for version, train in trains.items():
            mean, std = normal_mean_std(train)
            scale = np.where(std > 0, std, 1.0)
            prepared = {}
            score_streams = {}
            for group, value, candidate, block, weight, warmup in cases(model, factor):
                if args.weights_only and group != "anomaly_update_weight":
                    continue
                if block not in prepared:
                    prepared[block] = prepare_test(test, labels, mean, scale, block)
                values, truth = prepared[block]
                projection = (block, candidate.history_size, candidate.alpha, candidate.norm, candidate.epsilon)
                if projection not in score_streams:
                    score_streams[projection] = candidate.projection_scores(values)
                policy = "all" if weight == 1 else "slow_anomaly"
                result = candidate.apply_threshold(score_streams[projection], threshold_update=policy,
                                                   warmup_points=warmup, anomaly_update_weight=weight)
                if group == "anomaly_update_weight":
                    if weight == 1:
                        if version == "v0":
                            check_saved(args.baseline, truth, result)
                            verified.append(str(args.baseline))
                    elif version == "v0":
                        for old_weight, path in old_runs:
                            if old_weight == weight:
                                check_saved(path, truth, result)
                                verified.append(str(path))
                metrics = binary_metrics(truth, result.predictions)
                row = dict(version=version, group=group, value=value, downsample=block,
                           warmup_points=warmup if weight < 1 else 0, anomaly_update_weight=weight,
                           samples=len(values), train_rows=len(train),
                           false_positive_rate=metrics["fp"] / (metrics["fp"] + metrics["tn"]),
                           **asdict(candidate), **metrics)
                rows.append(row)
                print(f"{version} {group}={value:g} P={row['precision']:.4f} "
                      f"R={row['recall']:.4f} F1={row['f1']:.4f}")
            if args.with_compression:
                upper = normal_upper_bounds(train, factor, std)
                changed, _ = compress_above_bound(windows, upper, std, margin=3)
                compressed = model.detect((changed - mean) / scale)
                compressed_f1 = binary_metrics(window_labels, compressed.predictions)["f1"]
                original = next(r for r in rows if r["version"] == version
                                and r["group"] == "anomaly_update_weight" and r["value"] == 1)
                compression_rows.append(dict(version=version, margin=3, baseline_f1=original["f1"],
                                             compressed_f1=compressed_f1, delta_f1=compressed_f1-original["f1"]))
        if compression_rows:
            with (out / "compression.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=compression_rows[0].keys())
                writer.writeheader()
                writer.writerows(compression_rows)
        with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (out / "sources.json").write_text(json.dumps({
            "v0_baseline": baseline["result_path"],
            "v0_baseline_sha256": baseline["result_sha256"],
            "verified_v0_results": verified, "test_path": metadata["test_path"],
            "train_paths": {key: str(path) for key, path in train_paths.items()},
            "v0_preprocessing": v0_meta, "v1_preprocessing": v1_meta,
        }, indent=2) + "\n", encoding="utf-8")
        if args.weights_only:
            from .swat_report import write_paper_comparison
            from src.plot.swat_sensitivity import plot_weights
            v0, v1 = [r for r in rows if r["anomaly_update_weight"] == 1]
            paper = write_paper_comparison(v0, v1, out / "paper_comparison.csv")
            plot_weights(rows, out / "plots", paper=paper)
            return
        from src.plot.swat_sensitivity import plot_sensitivity
        from .swat_report import write_report
        paper = write_report(rows, anchors, fixed, len(verified), out / "experiments.md", latex=args.latex)
        plot_sensitivity(rows, anchors, out / "plots", paper=paper)
        print("Experiments:", out / "experiments.md")
        if args.latex:
            print("LaTeX:", out / "experiments.tex")


if __name__ == "__main__":
    main()
