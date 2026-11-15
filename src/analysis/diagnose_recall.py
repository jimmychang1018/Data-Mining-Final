"""Read-only result diagnosis: timelines, event misses and an independent Eq. (6)-(8) check."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from src.plot import plot_timeline, plot_missed_events

from src.step4.evaluation import evaluate_result
from src.step4.detector import binary_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    out = args.output_dir
    verified = evaluate_result(args.result)
    cfg = verified['metadata']['config']
    with np.load(args.result, allow_pickle=False) as z:
        y, pred, scores, thresholds = [z[k] for k in ('labels', 'predictions', 'scores', 'thresholds')]
    # Independent recurrence indexed as in the paper: t uses score t-1.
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
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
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
                  title='Official SWaT', mean=means, margin=margin)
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
    lines += ['', '圖：![完整時間線](timeline.png)','圖：![漏報最多的四段事件](largest_misses.png)','',
              '## 論文與實作核對','',
              '依專案 PDF 第 6–7 頁 Eq. (4)、(6)–(8)，投影與門檻均使用過去資訊；Eq. (6)(7) 使用 s_(t-1)。目前在本筆決策後更新統計，等價於下一筆開始時吸收上一筆分數。',
              f"獨立按論文索引重建全部門檻，最大絕對差 {diagnostics['threshold_max_absolute_error']:.3g}，未發現此部分的更新時序或公式錯誤。",
              '第 9 頁 §4.2 的 M=5、p=.1、三個 alpha=.9999、L∞ 與此次設定相符；測試每10筆中位數／標籤眾數、正常訓練集統計量標準化也相符。',
              '論文沒有明確交代 point adjustment、平票、尾端與正常資料 v0/v1 的選擇，不能由表格數字反推。Eq. (5) 後文字展開的 alpha 與正式 Eq. (4) 互換；本實作依正式 Eq. (4)。',
              '目前資料使用 Normal v0；原始測試有一處缺81秒。這些仍是可比性限制。','',
              '## 解讀與限制','',
              '後段門檻較高且逐點 Recall 較低，但不同區段的攻擊型態／持續時間不同，這個相關性不能單獨證明門檻上升造成與論文的全部差距。異常分數也會進入均值與變異數更新，符合論文公式。',
              f"alpha=.9999 的半衰期約 {diagnostics['alpha_half_life_points']:.0f} 點；若每點10秒約19.25小時，因此統計對後續資料有長時間影響。",
              '初始投影是單位矩陣，使第一筆分數為0；分數與門檻的早期成長也受初始化影響，不應把全程變化都解讀成異常污染。',
              f"若僅作診斷，把事件內一次命中展開為整段，P/R/F1 為 {diagnostics['point_adjusted_diagnostic_only']['precision']:.4%} / {diagnostics['point_adjusted_diagnostic_only']['recall']:.4%} / {diagnostics['point_adjusted_diagnostic_only']['f1']:.6f}，仍不是論文的組合。這不證明論文採此評估法，也不替換主指標。",'',
              '後續優先取得作者的評估與前處理程式，或將官方 Normal v1 作為預先聲明的版本對照。若另行改門檻或衰減參數，應標示方法變體，使用獨立校準資料決定設定，並保留目前論文設定的結果。','']
    largest = selected[0]
    lines += ['## 最大漏報來源', '', f"第 {largest['event']} 段連續標籤區間共有 {largest['points']} 點，TP={largest['tp']}、FN={largest['fn']}，占全部漏報 {largest['fn']/verified['fn']:.2%}。該段的圖顯示分數先升高、後逐漸下降，而門檻持續上升，後段分數落在門檻下。這是本次逐點 Recall 偏低的主要集中區間；此處事件編號是標籤區間編號。", '']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in diagnostics.items() if k!='source'},indent=2))
    print('Report:',out/'report.md')


if __name__=='__main__':
    main()
