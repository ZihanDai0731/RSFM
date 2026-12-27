"""Rebuild paper tables and validation trajectories from saved predictions and checkpoints."""
from pathlib import Path
import numpy as np, pandas as pd, json, math
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parent
TASKS=['NMNIST','Gesture','POKER']
titles=['N-MNIST','DVS Gesture','POKER-DVS']
def analyze(source=ROOT/'results',dest=ROOT/'summary'):
    source=Path(source);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    allrows=[];pairs=[];epochs=[]
    fig,axs=plt.subplots(1,3,figsize=(10.2,3.52))
    fig.subplots_adjust(top=.78,bottom=.24,left=.075,right=.985,wspace=.31)
    for task,title,ax in zip(TASKS,titles,axs):
        sub=source/task
        cfg=json.loads((sub/'config.json').read_text())
        runs=pd.read_csv(sub/'runs.csv')
        pred=pd.read_csv(sub/'predictions.csv')
        cp=pd.read_csv(sub/'checkpoints.csv')
        ids=pd.read_csv(ROOT/'cache'/(task+'.csv'))
        assert ids.id.is_unique
        assert len(runs)==6 and len(cp)==27 and len(pred)==6*cfg['n_test']
        assert np.all(runs.n_test==cfg['n_test'])
        if task=='Gesture': assert ids.groupby('user').split.nunique().max()==1
        for row in runs.itertuples():
            p=pred[(pred.method==row.method)&(pred.seed==row.seed)]
            assert list(p.id)==list(ids[ids.split=='test'].id)
            assert list(p.label)==list(ids[ids.split=='test'].label)
            assert (p.label==p.prediction).sum()==row.test_correct
            assert (p.label==p.last_prediction).sum()==row.last_test_correct
            track=cp[(cp.method==row.method)&(cp.seed==row.seed)]
            best=track.loc[track.val_correct.idxmax()]
            assert row.best_epoch==best.epoch and row.best_val_correct==best.val_correct
            assert np.isclose(row.train_s,track.train_s.iloc[-1])
        ax.axhline(0,ls='--',lw=1,c='#555F68',zorder=0)
        ax.scatter([1],[0],s=42,c='black',marker='D',zorder=4,label='RSFM target')
        for seed,color,marker in zip(cfg['seeds'],['#0b746e','#c5532e','#43689e'],['o','s','^']):
            run=cp[cp.seed==seed]
            rs=run[run.method=='RSFM'].iloc[0]
            sg=run[run.method=='SG-SNN'].sort_values('epoch')
            assert len(sg)==8 and sg.train_s.is_monotonic_increasing
            match=sg[sg.val_correct>=rs.val_correct]
            h=None if match.empty else match.iloc[0]
            pairs.append(dict(dataset=task,seed=seed,n_val=cfg['n_val'],target=int(rs.val_correct),
                    rs_total_s=rs.total_s,sg_first_epoch=h.epoch if h is not None else np.nan,
                    sg_first_s=h.total_s if h is not None else np.nan,matched_ratio=h.total_s/rs.total_s if h is not None else np.nan,
                    budget_ratio=sg.train_s.iloc[-1]/rs.train_s))
            ax.plot(sg.total_s/rs.total_s,sg.val_pct-rs.val_pct,color=color,marker=marker,ms=4,lw=1.3,
                    alpha=.86,label='SG seed '+str(seed))
            if h is not None:ax.scatter([h.total_s/rs.total_s],[h.val_pct-rs.val_pct],s=78,edgecolor=color,facecolor='none',lw=1.25)
        ax.set_title(title,fontsize=12,weight='bold',pad=9)
        ax.set_xlim(left=0)
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',lw=.45,alpha=.22);ax.tick_params(labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        allrows.append(runs);epochs.append(cp)
    axs[0].set_ylabel('Validation gap (pp)',fontsize=10)
    fig.text(.53,.105,'Elapsed training + validation time / paired RSFM time',ha='center',fontsize=10)
    h,l=axs[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=4,loc='upper center',frameon=False,fontsize=9.5)
    fig.text(.53,.014,'Open rings mark the first observed match. Each point on a line is one SG epoch end.',ha='center',fontsize=8.8,color='#435263')
    for ext in ['pdf','png']:fig.savefig(dest/('event_validation.'+ext),bbox_inches='tight',dpi=175)
    plt.close(fig)
    runs=pd.concat(allrows,ignore_index=True)
    pairs=pd.DataFrame(pairs)
    table=runs.groupby(['dataset','method'],sort=False).agg(test_mean=('test_pct','mean'),test_sd=('test_pct','std'),
        train_mean_s=('train_s','mean'),train_sd_s=('train_s','std'),last_pct=('last_test_pct','mean'),val_mean=('val_pct','mean')).reset_index()
    table.to_csv(dest/'comparison.csv',index=False)
    pairs.to_csv(dest/'matched.csv',index=False)
    runs.to_csv(dest/'per_seed.csv',index=False)
    pd.concat(epochs).to_csv(dest/'validation_log.csv',index=False)
    print(table.round(4).to_string(index=False))
    print(pairs.round(3).to_string(index=False))
    return table,pairs
if __name__=='__main__':analyze()
