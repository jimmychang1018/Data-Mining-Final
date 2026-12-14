import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ("swat-warmup", "wadi", "figure3", "figure4", "swat-weights")


def run_module(work, name, *args):
    log = work / "commands.log"
    cmd = [sys.executable, "-m", name, *map(str, args)]
    print(f"Running {name}", flush=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = env.get("TOPOMA_BLAS_THREADS", "1")
    with log.open("a", encoding="utf-8") as stream:
        print(subprocess.list2cmdline(cmd), file=stream, flush=True)
        result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited with {result.returncode}. See {log}")


def prepare_swat(work, data, version):
    from src.step1.swat import prepare_swat as from_excel, sha256
    cache = data / "SWaT" / f"official_{version}"
    raw = cache.parent / "Physical"
    workbooks = (f"SWaT_Dataset_Normal_{version}.xlsx", "SWaT_Dataset_Attack_v0.xlsx")
    if all((raw / name).is_file() for name in workbooks):
        if not cache.exists():
            cache = work / f"official_{version}"
        from_excel(raw, cache, version)
    else:
        manifest = cache / "preprocessing.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Provide the official SWaT workbooks in {raw} or the prepared cache at {cache}")
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if meta.get("normal_version") != version or any(
            sha256(cache / name) != meta["output_sha256"][name] for name in ("train.npy", "test.npz")
        ):
            raise ValueError(f"Invalid official {version} SWaT cache: {cache}")
    return cache


def swat_baseline(work, data, *, plots):
    cache = prepare_swat(work, data, "v0")
    out = work / "baseline"
    run_module(work, "src.main", "--train", cache / "train.npy", "--test", cache / "test.npz",
           "--config", ROOT / "config.json", "--output-root", out, "--plots", plots)
    result, = out.glob("*_detect/detection.npz")
    return result


def copy_results(out, *paths):
    out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copyfile(path, out / path.name)


def reproduce_swat_weights(work, data, baseline, out):
    cache = prepare_swat(work, data, "v1")
    run_module(work, "src.experiments.swat_sensitivity", "--baseline", baseline,
           "--v1-dir", cache, "--output-root", work, "--weights-only", "--with-compression")
    sweep, = work.glob("*_swat_experiments")
    copy_results(out, sweep / "plots/anomaly_weight.png", sweep / "plots/precision_recall_tradeoff.png",
           sweep / "paper_comparison.csv", sweep / "compression.csv")
    with (sweep / "metrics.csv").open() as src, (out / "weights.csv").open("w", newline="") as dst:
        rows = csv.DictReader(src)
        fields = ["version", "anomaly_update_weight", "warmup_points", "precision", "recall",
                  "f1", "tp", "fp", "fn", "tn", "false_positive_rate"]
        writer = csv.DictWriter(dst, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row for row in rows if row["group"] == "anomaly_update_weight")


def reproduce_warmup(work, baseline, out):
    run_module(work, "src.experiments.startup.diagnose", baseline, "--output-dir", work)
    run_module(work, "src.experiments.startup.warmup", baseline, "--output-dir", work, "--n", 0, 500, 1000, 2000, 5000)
    folder = baseline.parent
    copy_results(out, work / "startup_diagnosis.png", work / "warmup.png", folder / "plots/timeline.png")
    rows = json.loads((work / "warmup.json").read_text())["rows"]
    with (out / "warmup.csv").open("w", newline="") as dst:
        writer = csv.DictWriter(dst, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def reproduce_figure3(work, out):
    data = work / "synthetic"
    events = data / "events.json"
    ops = work / "operators"
    run_module(work, "src.experiments.figure3.synthetic", "--data-only", "--seed", 0, "--output-dir", data)
    run_module(work, "src.experiments.figure3.detection", "--data-dir", data, "--output-dir", work / "fig3ab")
    run_module(work, "src.experiments.figure3.save_operators", "--test", data / "test.npz", "--config",
           ROOT / "configs/synthetic/config.json", "--events", events, "--output-dir", ops)
    run_module(work, "src.experiments.figure3.heatmaps", "--report-only", "--operators", ops, "--events", events, "--output-dir", work / "fig3cd")
    copy_results(out, work / "fig3ab/fig3ab.png", work / "fig3ab/events.csv",
                 work / "fig3ab/overall_metrics.csv", work / "fig3cd/heatmap_window.png")
    diagonal = json.loads((work / "fig3cd/diagonal.json").read_text(encoding="utf-8"))
    with (out / "sensor_matches.csv").open("w", newline="") as dst:
        fields = ["id", "name", "before", "after", "top_sensor", "paper_sensor", "match"]
        writer = csv.DictWriter(dst, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(diagonal["results"]["window"])


def prepare_wadi(work, data_dir):
    from src.step1.wadi import ARRAY_FILES, cache_needs_raw_verification
    manifest = data_dir / "preprocessing.json"
    if manifest.is_file() and all((data_dir / name).is_file() for name in ARRAY_FILES):
        if not cache_needs_raw_verification(data_dir, json.loads(manifest.read_text(encoding="utf-8"))):
            return data_dir
    prepared = work / "prepared"
    run_module(work, "src.step1.prepare_wadi", "--data-dir", data_dir, "--output-dir", prepared)
    return prepared


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m src.main reproduce", description="Reproduce the five experiments in the TOPOMA project report.")
    parser.add_argument("experiment", choices=("all", *EXPERIMENTS))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT / "result/reproduce")
    args = parser.parse_args(argv)
    data = args.data_root.resolve()
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = Path(tempfile.mkdtemp(prefix=f"{stamp}_{args.experiment}_", dir=output))
    print(f"Run directory: {run}", flush=True)
    wadi = data / "WADI"
    baseline = None
    experiments = EXPERIMENTS if args.experiment == "all" else [args.experiment]
    index = ["# TOPOMA experiment results", ""]
    for name in experiments:
        work = run / "work" / name
        work.mkdir(parents=True)
        out = run / "report" / name
        if name.startswith("swat-") and baseline is None:
            baseline = swat_baseline(work, data, plots="timeline" if "swat-warmup" in experiments else "none")
        if name == "swat-warmup":
            reproduce_warmup(work, baseline, out)
        elif name == "swat-weights":
            reproduce_swat_weights(work, data, baseline, out)
        elif name == "figure3":
            reproduce_figure3(work, out)
        elif name == "wadi":
            wadi = prepare_wadi(work, wadi)
            run_module(work, "src.experiments.wadi", "--data-dir", wadi, "--output-dir", out)
        elif name == "figure4":
            wadi = prepare_wadi(work, wadi)
            run_module(work, "src.experiments.figure4", "--data-dir", wadi, "--output-dir", out, "--report-only")
        index.extend([f"## {name}", ""])
        for path in sorted(out.iterdir()):
            index.append(f"- [{path.name}]({name}/{path.name})")
        index.append("")
    (run / "report" / "README.md").write_text("\n".join(index), encoding="utf-8")
    print(f"Results: {run / 'report/README.md'}")
