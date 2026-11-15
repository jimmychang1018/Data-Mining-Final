"""Plot time-dependent metrics and score/threshold relationships on aligned results."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.dates as mdates
from .common import plt, load_result, save_figure, event_ranges


def result_times(report, labels):
    """Recover actual block-start timestamps, checking labels and grouping alignment."""
    meta = report['metadata']
    if 'test_path' not in meta and 'baseline' in meta:
        meta = json.loads(Path(meta['baseline']).with_suffix('.json').read_text())
    if 'test_path' not in meta:
        raise ValueError('Actual-time plots require a test_path or baseline with timestamps')
    factor = meta['downsample']
    with np.load(meta['test_path'], allow_pickle=False) as archive:
        timestamps = archive['timestamps']
        raw_labels = archive['y']
    limit = meta.get('test_samples_before_downsample',
                     meta.get('samples', len(labels))*factor + meta.get('test_dropped_tail', 0))
    n = limit // factor
    if len(labels) != n or limit > len(timestamps):
        raise ValueError('Result length and source timestamps do not align')
    truth = (raw_labels[:n*factor].reshape(n, factor).sum(1) > factor/2).astype(int)
    np.testing.assert_array_equal(truth, labels)
    times = timestamps[:n*factor:factor].astype('datetime64[s]')
    if not np.all(np.diff(times) > np.timedelta64(0, 's')):
        raise ValueError('Time plots require increasing timestamps')
    return times


def time_axis(ax):
    locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel('Dataset timestamp (start of each evaluated block)')


def window_metrics(times, arrays, hours):
    """Disjoint fixed wall-clock windows; undefined conditional rates are NaN."""
    groups = ((times-times[0])/np.timedelta64(hours, 'h')).astype(int)
    rows = []
    for group in np.unique(groups):
        mask = groups == group
        y, p = arrays['labels'][mask].astype(bool), arrays['predictions'][mask].astype(bool)
        tp, fp, fn, tn = [int(a.sum()) for a in (y&p, ~y&p, y&~p, ~y&~p)]
        rate = lambda num, den: num/den if den else float('nan')
        rows.append(dict(start=str(times[0]+group*np.timedelta64(hours, 'h')),
                         last_observed=str(times[mask][-1]),samples=int(mask.sum()),tp=tp,fp=fp,fn=fn,tn=tn,
                         precision=rate(tp,tp+fp),recall=rate(tp,tp+fn),f1=rate(2*tp,2*tp+fp+fn),
                         fpr=rate(fp,fp+tn),alarm_fraction=float(p.mean()),anomaly_fraction=float(y.mean())))
    return rows


def plot_time_metrics(runs, times, out, hours):
    fig, axes = plt.subplots(3,2,figsize=(16,11),sharex=True,layout='constrained')
    keys = ['precision','recall','f1','fpr','alarm_fraction','fn']
    titles = ['Precision','Recall','F1','False-positive rate','Alarm fraction / actual anomaly fraction','Missed anomaly points']
    rows_all = []
    for name, arrays, _ in runs:
        rows = window_metrics(times,arrays,hours)
        rows_all.extend([dict(method=name,**r) for r in rows])
        x = np.array([r['start'] for r in rows],dtype='datetime64[s]')
        for ax,key in zip(axes.flat,keys):
            ax.plot(x,[r[key] for r in rows],'.-',lw=1.1,label=name)
    axes[2,0].plot(x,[r['anomaly_fraction'] for r in rows],color='black',ls='--',label='Actual anomaly fraction')
    for ax,key,title in zip(axes.flat,keys,titles):
        ax.set_title(title);ax.grid(alpha=.2)
        if key!='fn':ax.set_ylim(-.03,1.03)
    axes[0,0].legend(fontsize=8)
    axes[2,0].legend(fontsize=8)
    for ax in axes[-1]:time_axis(ax)
    fig.suptitle(f'Disjoint {hours}-hour windows; undefined rates are gaps; final window may be partial')
    save_figure(fig,out/'metrics_over_time.png')
    with (out/'window_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows_all[0]));w.writeheader();w.writerows(rows_all)


def plot_strategy_times(runs,times,out):
    fig,axes=plt.subplots(len(runs),1,figsize=(16,3.2*len(runs)),sharex=True,squeeze=False,layout='constrained')
    for ax,(name,a,_) in zip(axes[:,0],runs):
        ax.plot(times,a['scores'],lw=.6,label='Score',color='steelblue')
        ax.plot(times,a['thresholds'],lw=1,label='Threshold',color='darkorange')
        for lo,hi in event_ranges(a['labels']):ax.axvspan(times[lo],times[hi-1],color='red',alpha=.10)
        ax.set_title(name);ax.set_ylabel('Score / threshold');ax.legend(loc='upper left')
    # Common y-scale allows direct visual comparison of threshold height.
    maximum=max(max(a['scores'].max(),a['thresholds'].max()) for _,a,_ in runs)
    for ax in axes[:,0]:ax.set_ylim(-.02*maximum,1.05*maximum)
    time_axis(axes[-1,0]);fig.suptitle('Score and threshold over actual time; red shading = anomaly labels')
    save_figure(fig,out/'strategies_over_time.png')


def plot_score_relations(runs,out):
    fig,axes=plt.subplots(1,len(runs),figsize=(6*len(runs),5.5),squeeze=False,layout='constrained')
    for ax,(name,a,_) in zip(axes[0],runs):
        y,p=a['labels'].astype(bool),a['predictions'].astype(bool)
        for mask,label,color in [(~y&~p,'TN','slategray'),(~y&p,'FP','orange'),(y&p,'TP','green'),(y&~p,'FN','crimson')]:
            ax.scatter(a['thresholds'][mask],a['scores'][mask],s=3,alpha=.3,color=color,label=f'{label}: {mask.sum()}')
        upper=max(a['scores'].max(),a['thresholds'].max())*1.05
        ax.plot([0,upper],[0,upper],'k--',lw=1,label='Score = threshold')
        ax.set_xlim(0,upper);ax.set_ylim(0,upper)
        ax.set_title(name);ax.set_xlabel('Threshold');ax.set_ylabel('Score');ax.legend(fontsize=8)
    fig.suptitle('All evaluated points: above diagonal = predicted anomaly')
    save_figure(fig,out/'score_vs_threshold.png')
    fig,axes=plt.subplots(2,len(runs),figsize=(6*len(runs),9),squeeze=False,layout='constrained')
    for i,(name,a,_) in enumerate(runs):
        for row in (0,1):
            ax=axes[row,i]
            for truth,label,color in [(0,'Normal','steelblue'),(1,'Anomaly','crimson')]:
                mask=a['labels']==truth
                if row:mask &= a['thresholds']>0
                values=a['scores'][mask] if row==0 else a['scores'][mask]/a['thresholds'][mask]
                values=np.sort(values)
                if len(values):ax.plot(values,np.arange(1,len(values)+1)/len(values),label=f'{label} (n={len(values)})',color=color)
            ax.set_xscale('symlog',linthresh=.01);ax.set_ylim(0,1);ax.grid(alpha=.2);ax.legend(fontsize=8)
            ax.set_ylabel('Cumulative fraction within class')
            ax.set_xlabel('Score (symlog scale)' if row==0 else 'Score / threshold (symlog scale)')
            if row:ax.axvline(1,color='black',ls='--');ax.set_title('Ratio > 1 triggers an alarm; zero thresholds omitted')
            else:ax.set_title(name)
    fig.suptitle('Normal vs anomaly score distributions (ECDF, all eligible points)')
    save_figure(fig,out/'score_distributions.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result',type=Path,nargs='+',required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--window-hours',type=int,default=6)
    args=parser.parse_args()
    if args.window_hours<1:parser.error('--window-hours must be positive')
    runs=[];times=None
    for path in args.result:
        arrays,report=load_result(path)
        t=result_times(report,arrays['labels'])
        if times is not None:
            np.testing.assert_array_equal(times,t)
            np.testing.assert_array_equal(runs[0][1]['labels'],arrays['labels'])
        else:times=t
        policy=report['metadata'].get('threshold_update','all')
        names={'all':'Original: update all','normal_only':'Skip anomaly updates','slow_anomaly':'Half-weight anomaly updates'}
        runs.append((names.get(policy,policy),arrays,report))
    out=args.output_dir;out.mkdir(parents=True,exist_ok=False)
    plot_time_metrics(runs,times,out,args.window_hours)
    plot_strategy_times(runs,times,out)
    plot_score_relations(runs,out)
    (out/'sources.json').write_text(json.dumps([r for _,_,r in runs],indent=2)+'\n')
    print('Saved figures and window_metrics.csv:',out.resolve())


if __name__=='__main__':main()
