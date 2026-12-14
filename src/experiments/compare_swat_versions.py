import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.main import build_parser, run
from src.step1.swat import prepare_swat, validate_reference_versions
from src.utils.run_artifacts import run_artifacts
from src.step4.evaluation import evaluate_result


def main():
    parser = argparse.ArgumentParser(description="Compare official Normal v0/v1 using an existing v0 run's exact config.")
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--v1-dir', type=Path, default=Path('data/SWaT/official_v1'))
    parser.add_argument('--raw-dir', type=Path, default=Path('data/SWaT/Physical'),
                        help='Official Excel folder, used if the v1 cache does not exist')
    parser.add_argument('--output-root', type=Path, default=Path('result'))
    args = parser.parse_args()
    baseline = evaluate_result(args.baseline)
    metadata = baseline['metadata']
    if metadata.get('method') != 'TOPOMA' or metadata.get('input_preprocessing',{}).get('normal_version') != 'v0':
        raise ValueError('Baseline must be official v0 TOPOMA result')
    config_path = args.baseline.parent / 'config.json'
    config = json.loads(config_path.read_text())
    if config['model'] != metadata['config'] or config['preprocessing']['downsample'] != metadata['downsample']:
        raise ValueError('Baseline config snapshot mismatch')
    cache_files = [args.v1_dir / name for name in ('train.npy', 'test.npz', 'preprocessing.json')]
    if not all(path.is_file() for path in cache_files):
        prepare_swat(args.raw_dir, args.v1_dir, normal_version='v1')
    train0 = np.load(metadata['train_path'], mmap_mode='r')
    train1 = np.load(args.v1_dir/'train.npy', mmap_mode='r')
    with np.load(metadata['test_path']) as t0, np.load(args.v1_dir/'test.npz') as t1:
        for k in ('x','y','timestamps'):
            np.testing.assert_array_equal(t0[k], t1[k])
        if len(t0['x']) != metadata['test_samples_before_downsample']:
            raise ValueError('Baseline is not a full-test run')
    v1manifest = json.loads((args.v1_dir/'preprocessing.json').read_text())
    if v1manifest['normal_version'] != 'v1':
        raise ValueError('Expected official v1 cache')
    sensors = metadata['input_preprocessing']['sensor_names']
    if v1manifest['sensor_names'] != sensors:
        raise ValueError('Sensor names and order differ between v0 and v1')
    offset = validate_reference_versions(train0, train1)
    run_args = build_parser().parse_args(['--train',str(args.v1_dir/'train.npy'),
                                         '--test',str(args.v1_dir/'test.npz'),
                                         '--config',str(config_path),'--output-root',str(args.output_root)])
    summary = run(run_args)
    v1 = evaluate_result(summary['output'])
    with np.load(args.baseline) as a, np.load(summary['output']) as b:
        np.testing.assert_array_equal(a['labels'],b['labels'])
        np.testing.assert_allclose(a['mean'],train0.mean(0))
        np.testing.assert_allclose(b['mean'],train1.mean(0))
        changed = int(np.sum(a['predictions'] != b['predictions']))
        gained = int(np.sum((a['labels']==1)&(a['predictions']==0)&(b['predictions']==1)))
        lost = int(np.sum((a['labels']==1)&(a['predictions']==1)&(b['predictions']==0)))
        score_delta = np.quantile(b['scores']-a['scores'],[0,.5,1]).tolist()
        threshold_delta = np.quantile(b['thresholds']-a['thresholds'],[0,.5,1]).tolist()
        stats=[dict(sensor=name,mean_v0=float(a['mean'][i]),mean_v1=float(b['mean'][i]),
                    scale_v0=float(a['scale'][i]),scale_v1=float(b['scale'][i]),
                    mean_shift_in_v0_std=float((b['mean'][i]-a['mean'][i])/a['scale'][i]),
                    scale_ratio_v1_v0=float(b['scale'][i]/a['scale'][i])) for i,name in enumerate(sensors)]
    report=dict(baseline=baseline,v1=v1,removed_rows=offset,v1_equals_v0_suffix=True,
                test_arrays_and_labels_identical=True,changed_predictions=changed,
                gained_true_positives=gained,lost_true_positives=lost,
                score_delta_min_median_max=score_delta,threshold_delta_min_median_max=threshold_delta)
    with run_artifacts(args.output_root,'normal_version_compare',{'config':config_path,'baseline':str(args.baseline)}) as folder:
        (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        with (folder/'sensor_statistics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
        lines=['# 官方 SWaT Normal v0/v1 對照','',
               f"v0：`{args.baseline}`；v1：`{summary['output']}`。",
               f'使用 v0 原執行的 config 快照；測試數值、時間戳與標籤逐項核對相同。v1 逐值等於 v0 移除前 {offset} 列後的資料。','',
               '| 指標 | v0 | v1 | v1 − v0 |','|---|---:|---:|---:|']
        for key in ('precision','recall','f1','tp','fp','fn','tn'):
            lines.append(f"| {key} | {baseline[key]:.6f} | {v1[key]:.6f} | {v1[key]-baseline[key]:+.6f} |")
        lines += ['',f'共有 {changed} 個預測改變；異常點新增命中 {gained} 個，原有命中失去 {lost} 個。',
                  f'分數差（v1−v0）的最小／中位／最大值：{score_delta}。',
                  f'門檻差的最小／中位／最大值：{threshold_delta}。','',
                  '圖表：[整體指標](plots/metrics.png)、[每 6 小時指標與漏報數](plots/metrics_over_time.png)、[分數與門檻時間線](plots/strategies_over_time.png)、[分數與門檻散點圖](plots/score_vs_threshold.png)、[分數分布](plots/score_distributions.png)。','',
                  '感測器統計量見 sensor_statistics.csv；scale 是標準化實際除數，常數欄設為1。','',
                  '這是資料版本對照，不依測試結果選擇預設版本。其他原始資料清理與論文評估細節仍可能不同。','']
        (folder/'report.md').write_text('\n'.join(lines),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k not in ('baseline','v1')},indent=2))
        from src.plot.artifacts import generate_run_plots
        generate_run_plots(summary['output'], compare=[args.baseline], output_dir=folder/'plots')
        print('Report:',folder/'report.md')


if __name__=='__main__':
    main()
