import argparse
from pathlib import Path
from .artifacts import generate_run_plots


def main():
    parser = argparse.ArgumentParser(description="Generate figures without rerunning detection: python -m src.plot.")
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='A new output directory')
    parser.add_argument('--compare', type=Path, nargs='*', default=[], help='Additional detection.npz files')
    parser.add_argument('--top-k', type=int, default=4)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    generate_run_plots(args.result, compare=args.compare, output_dir=args.output_dir,
                       mode="basic", top_k=args.top_k)


if __name__ == '__main__':
    main()
