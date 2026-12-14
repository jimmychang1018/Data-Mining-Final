import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.run_artifacts import run_artifacts
from src.step1.wadi import prepare_wadi


def main():
    parser = argparse.ArgumentParser(description="Convert verified WADI raw data to the common detector input format.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/WADI")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/wadi/config.json")
    parser.add_argument("--output-dir", type=Path, help="Write prepared arrays here (default: data directory)")
    args = parser.parse_args()
    with run_artifacts((args.output_dir.parent if args.output_dir else ROOT / "result"), "detect", {**vars(args), "action": "prepare_wadi"}):
        prepare_wadi(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
