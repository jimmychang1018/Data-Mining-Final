import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from src.utils.config import load_config
from src.step1.data import load_pair, prepare_test, reference_statistics
from src.step4 import binary_metrics
from src.step4.evaluation import evaluate_result
from src.utils.run_artifacts import run_artifacts


def main():
    parser=argparse.ArgumentParser(description="Prespecified threshold-update experiments; parameters fixed before each run.")
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,default=Path('result'))
    parser.add_argument('--policy',choices=['normal_only','slow_anomaly'],default='normal_only')
    parser.add_argument('--anomaly-update-weight', type=float, default=None,
                        help='slow_anomaly only: anomaly new-score weight multiplier in [0, 1] (default: 0.5)')
    args=parser.parse_args()
    if args.anomaly_update_weight is not None and args.policy != 'slow_anomaly':
        parser.error('--anomaly-update-weight requires --policy slow_anomaly')
    weight = args.anomaly_update_weight if args.anomaly_update_weight is not None else 0.5
    if not 0 <= weight <= 1:
        parser.error('--anomaly-update-weight must be finite and in [0, 1]')
    if args.policy == 'normal_only':
        weight = 0.0
    baseline=evaluate_result(args.baseline); meta=baseline['metadata']
    config=args.baseline.parent/'config.json'
    model,factor=load_config(config)
    if factor != meta['downsample'] or asdict(model) != meta['config']:
        raise ValueError('Baseline config mismatch')
    reference, stream = load_pair(meta['train_path'], meta['test_path'], data_key=meta.get('data_key'),
                                  label_key=meta.get('label_key'))
    train, test, y = reference.values, stream.values, stream.labels
    if len(test)!=meta['test_samples_before_downsample']:
        raise ValueError('Require a full-test baseline')
    mean, scale = reference_statistics(train)
    windows, truth = prepare_test(test, y, mean, scale, factor)
    with run_artifacts(args.output_root,'threshold_experiment',{'config':config,'baseline':args.baseline,'policy':args.policy,'anomaly_update_weight':weight}) as out:
        original=model.detect(windows)
        with np.load(args.baseline) as saved:
            np.testing.assert_array_equal(original.predictions,saved['predictions'])
            np.testing.assert_allclose(original.scores,saved['scores'],rtol=1e-10,atol=1e-10)
            np.testing.assert_array_equal(truth,saved['labels'])
        variant=model.apply_threshold(original.scores,threshold_update=args.policy,warmup_points=1000,anomaly_update_weight=weight)
        np.testing.assert_array_equal(original.scores,variant.scores)
        np.testing.assert_array_equal(original.thresholds[:1001],variant.thresholds[:1001])
        metrics=binary_metrics(truth,variant.predictions)
        np.savez_compressed(out/'detection.npz',labels=truth,predictions=variant.predictions,
                            scores=variant.scores,thresholds=variant.thresholds,mean=mean,scale=scale,
                            **stream.window_timestamps(len(windows), factor))
        summary={'method':'TOPOMA-'+args.policy+'-threshold','threshold_update':args.policy,'anomaly_update_weight':weight,'warmup_points':1000,
                 'config':meta['config'],'downsample':factor,'metrics':metrics,'baseline':str(args.baseline),
                 'input_preprocessing':meta.get('input_preprocessing'),
                 'skipped_updates':int(variant.predictions[1000:].sum()) if weight == 0 else 0,
                 'slowed_updates':int(variant.predictions[1000:].sum()) if 0 < weight < 1 else 0,
                 'post_warmup_points':len(variant.predictions[1000:]),'parameter_search':False,'exploratory_same_test_set':True}
        (out/'detection.json').write_text(json.dumps(summary,indent=2)+'\n')
        (out/'config.json').write_text(config.read_text())
        policy_note = f'異常新分數更新倍率為 {weight:g}；均值與變異數的有效 alpha = 1-(1-alpha)*{weight:g}。倍率 0 表示跳過更新，1 表示完整更新。'
        lines=['# 門檻變體：'+args.policy,'',policy_note,'',
               '前1000點全部更新，其後正常分數照常更新，異常分數依上述策略處理。投影與分數不變。暖機長度固定，沒有搜尋最佳參數。這是在同一測試集上的探索性對照，不能當作獨立泛化驗證。',
               '這是方法變體，不是論文重現；暖機仍可能包含真實攻擊。', '',
               '| 指標 | 原始 | 變體 | 差值 |','|---|---:|---:|---:|']
        for k in metrics: lines.append(f'| {k} | {baseline[k]:.6f} | {metrics[k]:.6f} | {metrics[k]-baseline[k]:+.6f} |')
        n0=int((truth==0).sum())
        fpr = (f"正常點誤報率：原始 {baseline['fp']/n0:.2%}；變體 {metrics['fp']/n0:.2%}。"
               if n0 else "沒有正常視窗，無法計算正常點誤報率。")
        lines += ['', fpr,
                  f"暖機後跳過更新 {summary['skipped_updates']} 次、減慢更新 {summary['slowed_updates']} 次，共 {summary['post_warmup_points']} 點。",
                  '已核對原始預測可重現、兩者分數逐點完全相同、暖機期間門檻完全相同。','']
        (out/'report.md').write_text('\n'.join(lines))
        from src.plot.artifacts import generate_run_plots
        summary['plots_dir'] = generate_run_plots(out/'detection.npz', compare=[args.baseline])
        (out/'detection.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary,indent=2));print('Report:',out/'report.md')


if __name__=='__main__': main()
