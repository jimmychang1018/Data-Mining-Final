"""Generate figures without rerunning detection: python -m src.plot."""
import argparse
import json
from pathlib import Path
from .common import load_result
from . import plot_timeline, plot_missed_events, plot_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='A new output directory')
    parser.add_argument('--compare', type=Path, nargs='*', default=[], help='Additional detection.npz files')
    parser.add_argument('--top-k', type=int, default=4)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    arrays, report = load_result(args.result)
    comparisons = [(args.result, report)]
    for path in args.compare:
        _, other = load_result(path)
        comparisons.append((path, other))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    name = report['metadata'].get('method', 'Detection')
    plot_timeline(arrays['scores'], arrays['thresholds'], arrays['labels'], arrays['predictions'],
                  args.output_dir/'timeline.png', title=name)
    plot_missed_events(arrays['scores'], arrays['thresholds'], arrays['labels'], arrays['predictions'],
                       args.output_dir/'largest_misses.png', top_k=args.top_k)
    plot_metrics([(f"{r['metadata'].get('method', 'Detection')}\n{p.parent.name}", r)
                  for p, r in comparisons], args.output_dir/'metrics.png')
    (args.output_dir/'sources.json').write_text(json.dumps([r for _, r in comparisons], indent=2)+'\n')
    print(f'Figures: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
