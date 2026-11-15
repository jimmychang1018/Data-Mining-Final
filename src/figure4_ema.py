"""Reproduce Figure 4(c,d) structure using the user's WADI NPZ.
Run with Python and numpy/matplotlib; input files are never modified.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import argparse, json, csv, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.step2 import update_operator, anomaly_score, projection_operator
from src.step4 import TOPOMA

def main():
    ap=argparse.ArgumentParser()
    project=Path(__file__).resolve().parents[1]
    ap.add_argument('--config',type=Path,default=project/'configs/figure4_ema.json')
    ap.add_argument('--data',type=Path)
    ap.add_argument('--output',type=Path)
    a=ap.parse_args()
    cfg=json.loads(a.config.read_text(encoding='utf-8'))
    a.data=a.data or project/cfg['data_dir']
    a.output=a.output or project/cfg['output_dir']
    a.exclude_sensor=cfg['excluded_sensors']
    REAL=cfg['model']
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError('Output is not empty; specify a new --output directory')
    a.output.mkdir(exist_ok=True,parents=True)
    z=np.load(a.data/'test.npz',allow_pickle=False);raw=z['x'];y=z['y']
    train=np.load(a.data/'train.npy',mmap_mode='r',allow_pickle=False)
    names=json.loads((a.data/'preprocessing.json').read_text(encoding='utf-8'))['sensor_names']
    if set(a.exclude_sensor)-set(names):
        raise ValueError('Unknown excluded sensor')
    if a.exclude_sensor and a.output.name=='figure4_abcd_output':
        raise ValueError('Specify a separate --output for exclusion experiments')
    assert raw.shape[1]==train.shape[1]==len(names)==127
    assert np.isfinite(raw).all()
    # Chunked pooled population moments avoid materializing the 1.2 GB train array.
    count=0;mean=np.zeros(127);m2=np.zeros(127)
    for start in range(0,len(train),20000):
        b=np.asarray(train[start:start+20000]);assert np.isfinite(b).all()
        n=len(b);bm=b.mean(0);delta=bm-mean;total=count+n
        m2+=((b-bm)**2).sum(0)+delta**2*count*n/total
        mean+=delta*n/total;count=total
    scale=np.sqrt(m2/count);scale=np.where(scale>0,scale,1)
    groups=len(raw)//10
    x=(np.median(raw[:groups*10].reshape(groups,10,127),axis=1)-mean)/scale
    kept=[i for i,name in enumerate(names) if name not in a.exclude_sensor]
    x=x[:,kept];mean=mean[kept];scale=scale[kept];names=[names[i] for i in kept]
    if len(names)<6:raise ValueError('Need at least six sensors')
    labels=(y[:groups*10].reshape(groups,10).sum(1)>5).astype('int8')
    print('Prepared',x.shape,flush=True)
    model=TOPOMA(**REAL);res=model.detect(x);t=int(np.argmax(res.scores))
    assert 0<t<len(x)-1
    # Reuse shared update/score functions; no detector source modification needed.
    op=np.eye(x.shape[1]);mats={}
    for i in range(t+2):
        op=update_operator(op,x[max(0,i-model.history_size):i].T,
                           model.history_size,model.alpha,model.epsilon)
        np.testing.assert_allclose(anomaly_score(op,x[i],model.norm),res.scores[i],rtol=1e-10,atol=1e-10)
        if i==t:mats['ema_before']=op.copy()
        if i==t+1:mats['ema_after']=op.copy()
    mats['local_before']=projection_operator(x[max(0,t-model.history_size):t].T,model.epsilon)
    mats['local_after']=projection_operator(x[max(0,t+1-model.history_size):t+1].T,model.epsilon)
    summary={'input':str(a.data/'test.npz'),'input_sha256':hashlib.sha256((a.data/'test.npz').read_bytes()).hexdigest(),
      'raw_shape':list(raw.shape),'processed_shape':list(x.shape),'train_rows':count,
      'excluded_sensors':a.exclude_sensor,'sensor_names':names,'original_sensor_indices':kept,
      'crop_train_rows':0,'downsample':10,'discarded_test_tail':len(raw)%10,
      'parameters':REAL,'peak_index_zero_based':t,'peak_step_one_based':t+1,
      'peak_raw_rows_zero_based':[t*10,t*10+9],'peak_score':float(res.scores[t]),
      'peak_threshold':float(res.thresholds[t]),'peak_ground_truth':int(labels[t]),
      'comparison':'before excludes x[t]; after includes x[t], shifts history by one processed sample',
      'caveat':'Paper does not specify precise operator snapshot indices or epsilon. Adjacent local Eq2 and EMA Eq4 snapshots are supplied; 126-sensor ablation, not exact paper reproduction.'}
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    from src.step3 import AdaptiveThreshold
    moments=AdaptiveThreshold(probability=model.probability,alpha_mean=model.alpha_mean,alpha_variance=model.alpha_variance)
    means=[];stds=[]
    for score in res.scores:
        means.append(moments.mean);stds.append(np.sqrt(moments.variance));moments.update(score)
    np.testing.assert_allclose(np.array(means)+np.array(stds)/np.sqrt(2*model.probability),res.thresholds)
    def panel_a(ax):
        ax.plot(x,lw=.35,alpha=.6)
        low=float(x.min());span=float(np.ptp(x));base=low-.1*span
        ax.plot(np.arange(len(x)),base+labels*.07*span,color='black',lw=.9,label='True label (offset): low=normal, high=attack')
        ax.set(title='(a) WADI test set with anomaly labels',xlabel='Time step (10-second bins, 0-based)',ylabel='Standardized sensor measurement')
        ax.legend(fontsize=8,loc='lower left');ax.grid(alpha=.15)
    def panel_b(ax):
        for values,label in [(res.scores,'Anomaly score'),(means,'Mean statistic'),(stds,'Stddev statistic'),(res.thresholds,'Threshold')]:
            ax.plot(values,lw=.8,label=label)
        ax.axvline(t,color='black',ls='--',lw=.8)
        ax.annotate(f'Highest score: {t}',xy=(t,res.scores[t]),xytext=(15,-15),textcoords='offset points',fontsize=9)
        ax.set(title='(b) TOPOMA detection result',xlabel='Time step (10-second bins, 0-based)',ylabel='Detection output')
        ax.legend(fontsize=8);ax.grid(alpha=.15)
    for suffix,draw in [('a',panel_a),('b',panel_b)]:
        f,axis=plt.subplots(figsize=(11,4.5),layout='constrained');draw(axis)
        f.savefig(a.output/f'figure4_{suffix}.png',dpi=200);f.savefig(a.output/f'figure4_{suffix}.svg');plt.close(f)
    rows=[]
    for kind in ['local', 'ema']:
        delta=np.abs(mats[kind+'_after']-mats[kind+'_before']);diag=np.diag(delta)
        order=np.argsort(-diag,kind='stable');chosen=list(order[:3])+list(order[-3:])
        summary[kind]={'top3':[names[i] for i in order[:3]],'bottom3':[names[i] for i in order[-3:]],'max_matrix_change':float(delta.max())}
        for rank,i in enumerate(order,1):rows.append([kind,rank,int(i),kept[i],names[i],float(diag[i])])
        fig,ax=plt.subplots(1,2,figsize=(15,5.4),gridspec_kw={'width_ratios':[1,1.55]},layout='constrained')
        im=ax[0].imshow(delta,cmap='viridis',origin='upper',vmin=0)
        fig.colorbar(im,ax=ax[0],shrink=.85,label='Absolute change')
        ax[0].set(xlabel='Sensor index (0-based)',ylabel='Sensor index (0-based)',title='(c) Absolute operator difference')
        colors=['#d62728','#ff7f0e','#9467bd','#2ca02c','#17becf','#1f77b4']
        for j,i in enumerate(chosen):
            label=f'{names[i]}: '+(f'top {j+1}' if j<3 else f'bottom {6-j}')
            ax[1].plot(np.arange(len(x)),x[:,i],lw=.85,color=colors[j],label=label)
        ax[1].axvline(t,color='#444444',ls='--',lw=.8,label=f'Peak score: index {t}')
        ax[1].set(xlabel='Time step (10-second bins, 0-based)',ylabel='Standardized sensor measurement',title='(d) Top 3 / bottom 3 diagonal-change sensors')
        ax[1].legend(loc='best',fontsize=8);ax[1].grid(alpha=.18)
        fig.suptitle(f'WADI | {"Local projection (Eq. 2)" if kind=="local" else "Moving-average operator (Eq. 4)"} | peak index {t}',fontsize=14)
        fig.savefig(a.output/f'figure4_cd_{kind}.png',dpi=220)
        fig.savefig(a.output/f'figure4_cd_{kind}.svg')
        plt.close(fig)
        def panel_c(axis):
            img=axis.imshow(delta,cmap='viridis',origin='upper',vmin=0)
            axis.set(title=f'(c) Absolute difference ({kind})',xlabel='Sensor index (0-based)',ylabel='Sensor index (0-based)')
            axis.figure.colorbar(img,ax=axis,shrink=.85,label='Absolute change')
        def panel_d(axis):
            for j,i in enumerate(chosen):
                label=f'{names[i]}: '+(f'top {j+1}' if j<3 else f'bottom {6-j}')
                axis.plot(x[:,i],lw=.8,color=colors[j],label=label)
            axis.axvline(t,color='black',ls='--',lw=.8,label=f'Peak index {t}')
            axis.set(title=f'(d) Sensor readings ({kind} ranking)',xlabel='Time step (10-second bins, 0-based)',ylabel='Standardized sensor measurement')
            axis.legend(fontsize=7);axis.grid(alpha=.15)
        for suffix,draw in [('c',panel_c),('d',panel_d)]:
            f,axis=plt.subplots(figsize=(9,5),layout='constrained');draw(axis)
            f.savefig(a.output/f'figure4_{suffix}_{kind}.png',dpi=200);f.savefig(a.output/f'figure4_{suffix}_{kind}.svg');plt.close(f)
        f,axes=plt.subplots(2,2,figsize=(16,10),layout='constrained')
        panel_a(axes[0,0]);panel_b(axes[1,0]);panel_c(axes[0,1]);panel_d(axes[1,1])
        f.suptitle(f'WADI | {len(names)} sensors | {kind} | peak {t}'+ (' | excluded: '+', '.join(a.exclude_sensor) if a.exclude_sensor else ''),fontsize=13)
        f.savefig(a.output/f'figure4_abcd_{kind}.png',dpi=180);f.savefig(a.output/f'figure4_abcd_{kind}.svg');plt.close(f)
    with (a.output/'sensor_ranking.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['operator','rank','sensor_index','original_sensor_index','sensor','absolute_diagonal_change']);w.writerows(rows)
    np.savez_compressed(a.output/'operators_and_scores.npz',**mats,scores=res.scores,thresholds=res.thresholds,mean_statistic=means,stddev_statistic=stds,labels=labels,peak_index=t,mean=mean,scale=scale)
    (a.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    # Additional paper-scale view; never rescale the matrix values themselves.
    f,axis=plt.subplots(figsize=(8,6),layout='constrained')
    im=axis.imshow(delta,cmap='viridis',vmin=0,vmax=cfg['paper_color_max'])
    f.colorbar(im,ax=axis,label='Absolute EMA difference')
    axis.set(title='(c) EMA difference: fixed paper-comparison scale',xlabel='Sensor index (0-based)',ylabel='Sensor index (0-based)')
    for ext in ['png','svg']:f.savefig(a.output/f'figure4_c_ema_paper_scale.{ext}',dpi=200)
    plt.close(f)
    (a.output/'config_used.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print('Saved to',a.output,'peak index',t,'score',res.scores[t],flush=True)
if __name__=='__main__':main()
