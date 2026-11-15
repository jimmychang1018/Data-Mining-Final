"""Generate figures beside a completed detector result, before marking the run complete."""
import json
from pathlib import Path
import numpy as np
from .common import load_result, plt, save_figure
from .timeline import plot_timeline
from .events import plot_missed_events
from .comparison import plot_metrics
from .relationships import result_times, plot_time_metrics, plot_strategy_times, plot_score_relations


def _has_timestamps(report):
    meta = report['metadata']
    if 'test_path' not in meta and 'baseline' in meta:
        meta = json.loads(Path(meta['baseline']).with_suffix('.json').read_text())
    path = Path(meta['test_path']) if 'test_path' in meta else None
    if path is None or not path.exists() or path.suffix.lower() != '.npz':
        return False
    with np.load(path, allow_pickle=False) as archive:
        return {'timestamps', 'y'}.issubset(archive.files)


def generate_run_plots(result_path, *, compare=(), output_dir=None):
    """Return plot directory; missing labels/timestamps limit only applicable figures.

    Other validation/rendering failures propagate so a run is not marked completed
    with silently missing requested plots. Existing folders are never overwritten.
    """
    result_path = Path(result_path)
    out = Path(output_dir) if output_dir is not None else result_path.parent/'plots'
    with np.load(result_path, allow_pickle=False) as archive:
        labeled = 'labels' in archive.files
        if not labeled:
            scores, thresholds, predictions = [archive[k] for k in ('scores', 'thresholds', 'predictions')]
    if not labeled:
        if compare:
            raise ValueError('Comparing detector metrics requires labels')
        if (scores.ndim != 1 or not len(scores) or thresholds.shape != scores.shape
                or predictions.shape != scores.shape or not np.isfinite(scores).all()
                or not np.isfinite(thresholds).all()
                or not np.array_equal(predictions, scores > thresholds)):
            raise ValueError('Invalid unlabelled detection arrays')
        out.mkdir(parents=True, exist_ok=False)
        fig, ax = plt.subplots(figsize=(14, 5), layout='constrained')
        ax.plot(scores, label='Score'); ax.plot(thresholds, label='Threshold')
        ax.set_xlabel('Evaluated row index'); ax.set_title('Detection (ground truth unavailable)'); ax.legend()
        save_figure(fig, out/'timeline.png')
        (out/'plots.json').write_text(json.dumps({'labels_available': False,
              'source': str(result_path.resolve()), 'note': 'Metrics and event plots require ground truth.'}, indent=2)+'\n')
        print(f'Figures saved: {out}')
        return str(out)
    runs = []
    for path in (result_path, *map(Path, compare)):
        arrays, report = load_result(path)
        name = report['metadata'].get('method', 'Detection') + '\n' + path.parent.name
        runs.append((name, arrays, report))
    out.mkdir(parents=True, exist_ok=False)
    name, arrays, _ = runs[0]
    plot_timeline(arrays['scores'], arrays['thresholds'], arrays['labels'], arrays['predictions'],
                  out/'timeline.png', title=name)
    plot_missed_events(arrays['scores'], arrays['thresholds'], arrays['labels'], arrays['predictions'],
                       out/'largest_misses.png')
    plot_metrics([(n, r) for n, _, r in runs], out/'metrics.png')
    plot_score_relations(runs, out)
    time_ready = all(_has_timestamps(r) for _, _, r in runs)
    if time_ready:
        times = result_times(runs[0][2], runs[0][1]['labels'])
        for _, other, report in runs[1:]:
            np.testing.assert_array_equal(times, result_times(report, other['labels']))
            np.testing.assert_array_equal(runs[0][1]['labels'], other['labels'])
        plot_time_metrics(runs, times, out, 6)
        plot_strategy_times(runs, times, out)
    (out/'sources.json').write_text(json.dumps([r for _, _, r in runs], indent=2)+'\n')
    (out/'plots.json').write_text(json.dumps({'labels_available': True,
          'actual_time_available': time_ready,
          'note': 'Actual-time figures require source timestamps; index timeline is always generated.'}, indent=2)+'\n')
    print(f'Figures saved: {out}')
    return str(out)
