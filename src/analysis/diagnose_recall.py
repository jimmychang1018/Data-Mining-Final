import argparse
import csv
import json
from pathlib import Path

import numpy as np
from src.plot import plot_timeline, plot_missed_events

from src.step4.evaluation import evaluate_result
from src.step4.detector import binary_metrics


def main():
    parser = argparse.ArgumentParser(description="Read-only result diagnosis: timelines, event misses and an independent Eq. (6)-(8) check.")
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    verified = evaluate_result(args.result)
    meta = verified['metadata']
    preprocessing = meta.get('input_preprocessing') or {}
    version = preprocessing.get('normal_version')
    if (meta.get('method') != 'TOPOMA' or meta.get('threshold_update', 'all') != 'all'
            or version not in ('v0', 'v1') or 'SWaT' not in preprocessing.get('source', '')):
        parser.error('Expected a full-update TOPOMA result with official SWaT source metadata')
    cfg = meta['config']
    out.mkdir(parents=True, exist_ok=False)
    with np.load(args.result, allow_pickle=False) as z:
        y, pred, scores, thresholds = [z[k] for k in ('labels', 'predictions', 'scores', 'thresholds')]
    means, variances = np.zeros(len(y)), np.zeros(len(y))
    for i in range(1, len(y)):
        if i == 1:
            means[i] = scores[0]
        else:
            means[i] = cfg['alpha_mean']*means[i-1] + (1-cfg['alpha_mean'])*scores[i-1]
            variances[i] = cfg['alpha_variance']*variances[i-1] + (1-cfg['alpha_variance'])*(scores[i-1]-means[i])*(scores[i-1]-means[i-1])
    margin = np.sqrt(np.maximum(variances, 0)/(2*cfg['probability']))
    reconstructed = means + margin
    np.testing.assert_allclose(reconstructed, thresholds, rtol=1e-12, atol=1e-12)
    d = np.diff(np.r_[0, y, 0])
    starts, ends = np.flatnonzero(d==1), np.flatnonzero(d==-1)
    events=[]
    for n,(a,b) in enumerate(zip(starts,ends),1):
        hits=np.flatnonzero(pred[a:b])
        events.append(dict(event=n,start=int(a),end_exclusive=int(b),points=int(b-a),
                           tp=int(len(hits)),fn=int(b-a-len(hits)),recall=float(len(hits)/(b-a)),
                           first_hit_offset=int(hits[0]) if len(hits) else None,
                           score_median=float(np.median(scores[a:b])),threshold_median=float(np.median(thresholds[a:b]))))
    blocks=[]
    for a,b in zip([0,10000,20000,30000],[10000,20000,30000,len(y)]):
        if a>=len(y): continue
        b=min(b,len(y))
        blocks.append(dict(start=a,end_exclusive=b,**binary_metrics(y[a:b],pred[a:b]),
                           threshold_median=float(np.median(thresholds[a:b]))))
    for name,rows in [('events.csv',events),('time_blocks.csv',blocks)]:
        with (out/name).open('w',newline='') as f:
            fields = (["event", "start", "end_exclusive", "points", "tp", "fn", "recall",
                       "first_hit_offset", "score_median", "threshold_median"]
                      if name == "events.csv" else list(rows[0]))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    adjusted=pred.copy()
    for a,b in zip(starts,ends):
        if pred[a:b].any(): adjusted[a:b]=1
    hit_events=[e for e in events if e['tp']]
    diagnostics=dict(source=verified,threshold_max_absolute_error=float(np.max(abs(reconstructed-thresholds))),
                     events=len(events),events_hit=len(hit_events),
                     fn_in_hit_events=sum(e['fn'] for e in hit_events),
                     fn_in_missed_events=sum(e['fn'] for e in events if not e['tp']),
                     point_adjusted_diagnostic_only=binary_metrics(y,adjusted),
                     alpha_half_life_points=float(np.log(.5)/np.log(cfg['alpha_mean'])))
    (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    plot_timeline(scores, thresholds, y, pred, out/'timeline.png',
                  title=f'Official SWaT ({version})', mean=means, margin=margin)
    plot_missed_events(scores, thresholds, y, pred, out/'largest_misses.png')
    selected=sorted(events,key=lambda e:e['fn'],reverse=True)[:4]
    lines=['# 官方 SWaT Recall 診斷','',f"來源：`{args.result}`；SHA-256：`{verified['result_sha256']}`。",'',
           '主指標採原始逐點預測，不修改分數、門檻或模型參數。','',
           '| 指標 | 本次 | 論文 Table 1 |','|---|---:|---:|',
           f"| Precision | {verified['precision']:.4%} | 24.57% |",f"| Recall | {verified['recall']:.4%} | 73.36% |",f"| F1 | {verified['f1']:.6f} | 0.37 |",'',
           '## 直接觀察','',
           f"共有 {len(events)} 段連續異常標籤區間，{len(hit_events)} 段至少命中一點。區間依降採樣後標籤切分，不等同官方攻擊清單的事件個數。",
           f"漏報中 {diagnostics['fn_in_hit_events']} 點來自已有命中的事件，{diagnostics['fn_in_missed_events']} 點來自完全漏報的事件。",'',
           '| 測試點區間（左閉右開） | TP | FN | Recall | 門檻中位數 |','|---|---:|---:|---:|---:|']
    for b in blocks: lines.append(f"| {b['start']}–{b['end_exclusive']} | {b['tp']} | {b['fn']} | {b['recall']:.2%} | {b['threshold_median']:.3f} |")
    lines.extend([
        '', '![完整時間線](timeline.png)', '![漏報最多的事件](largest_misses.png)', '',
        '## 資料與參數', '',
        f"正常參考集為 SWaT {version}，每 {meta['downsample']} 筆為一個視窗。",
        f"M={cfg['history_size']}，p={cfg['probability']}，投影保留係數={cfg['alpha']}，"
        f"門檻平均與變異數保留係數分別為 {cfg['alpha_mean']} 和 {cfg['alpha_variance']}，"
        f"使用 {cfg['norm']} 範數。",
        f"平均值的半衰期為 {diagnostics['alpha_half_life_points']:.2f} 個視窗。",
        f"按論文索引重建門檻，與存檔的最大絕對差為 {diagnostics['threshold_max_absolute_error']:.3g}。",
        '', '## 事件診斷', '',
        f"將事件內一次命中展開為整段時，診斷用 P/R/F1 為 "
        f"{diagnostics['point_adjusted_diagnostic_only']['precision']:.4%} / "
        f"{diagnostics['point_adjusted_diagnostic_only']['recall']:.4%} / "
        f"{diagnostics['point_adjusted_diagnostic_only']['f1']:.6f}。",
    ])
    if verified['fn']:
        largest = selected[0]
        lines.append(f"第 {largest['event']} 段的漏報最多，"
                     f"FN={largest['fn']}，占全部漏報的 {largest['fn']/verified['fn']:.2%}。")
    else:
        lines.append('本次沒有漏報。')
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in diagnostics.items() if k!='source'},indent=2))
    print('Report:',out/'report.md')


if __name__=='__main__':
    main()
