"""Recompute four paired benchmarks entirely from local CSVs. No torch or network."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
OUT=BASE.parent/'generated'/'benchmarks'
NAMES={'MNIST':'MNIST','NMNIST':'N-MNIST','Gesture':'DVS Gesture','POKER':'POKER-DVS'}
METHODS=['RSFM','SG-SNN']
SEEDS=[11,22,33]

def read_data(key):
    mn=key=='MNIST'
    src=BASE/'mnist' if mn else BASE/'events/results'/key
    cfg=json.loads((src/'config.json').read_text('utf8'))
    r=pd.read_csv(src/'runs.csv')
    t=pd.read_csv(src/'checkpoints.csv')
    if mn:
        cfg=cfg['config']
        ids=np.load(src/'split_ids.npz')
        rng=np.random.default_rng(cfg['split_seed'])
        perm=rng.permutation(60000)
        for split,expected in [('train',perm[:10000]),('val',perm[-5000:][:3000]),('test',rng.permutation(10000)[:2000])]:
            assert np.array_equal(ids[split],expected)
        for frame in (r,t):
            frame['method']=frame.method.replace({'RanSNN':'RSFM'})
        r=r[r.method!='ELM'].copy()
        t=t[t.method!='ELM'].copy()
        r['test_correct']=np.rint(r.test_acc*cfg['n_test']).astype(int)
        assert np.allclose(r.test_acc,r.test_correct/cfg['n_test'])
        r['test_pct']=100*r.test_correct/cfg['n_test']
        r['last_test_pct']=np.nan
        r['best_val_correct']=np.rint(r.best_val_acc*cfg['n_val']).astype(int)
        t['total_s']=t.train_val_s
        t['val_correct']=np.rint(t.val_acc*cfg['n_val']).astype(int)
        t['loss']=t.train_loss
    else:
        ids=pd.read_csv(BASE/'events/cache'/(key+'.csv'))
        assert ids.id.is_unique
        for split in ['train','val','test']:assert (ids.split==split).sum()==cfg['n_'+split]
        if key=='Gesture':assert ids.groupby('user').split.nunique().max()==1
        pred=pd.read_csv(src/'predictions.csv')
        assert len(pred)==cfg['n_test']*6
        test=ids.query("split=='test'")
        for row in r.itertuples():
            g=pred[(pred.method==row.method)&(pred.seed==row.seed)]
            assert np.array_equal(g.id,test.id) and np.array_equal(g.label,test.label)
            for name,count,pct in [('prediction',row.test_correct,row.test_pct),('last_prediction',row.last_test_correct,row.last_test_pct)]:
                assert (g[name]==g.label).sum()==count and np.isclose(100*count/len(g),pct)
        assert np.allclose(t.train_s+t.val_s,t.total_s)
    assert len(r)==6 and len(t)==27 and cfg['seeds']==SEEDS
    for frame in (r,t):
        frame['dataset']=NAMES[key]
        frame['n_val']=cfg['n_val']
    r['n_test']=cfg['n_test']
    t['val_pct']=100*t.val_correct/t.n_val
    return r,t

def compute():
    OUT.mkdir(exist_ok=True,parents=True)
    checkpoints=[];runs=[];pairs=[];recall=[];by_user=[];summary=[]
    for key,name in NAMES.items():
        r,t=read_data(key)
        checkpoints.append(t[['dataset','method','seed','epoch','train_s','total_s','n_val','val_correct','val_pct','loss']])
        for seed in SEEDS:
            pair=dict(dataset=name,seed=seed)
            for method in METHODS:
                g=t[(t.seed==seed)&(t.method==method)].sort_values('epoch')
                z=r[(r.seed==seed)&(r.method==method)]
                assert len(z)==1 and list(g.epoch)==([1] if method=='RSFM' else list(range(1,9)))
                row=z.iloc[0]
                best=g.loc[g.val_correct.idxmax()]
                assert best.epoch==row.best_epoch and best.val_correct==row.best_val_correct
                assert g.total_s.is_monotonic_increasing and g.train_s.is_monotonic_increasing
                assert np.isclose(row.train_s,g.iloc[-1].train_s)
                reached=g[g.val_correct*10>=9*g.n_val]
                runs.append(dict(dataset=name,method=method,seed=seed,n_test=row.n_test,test_correct=row.test_correct,
                         test_pct=row.test_pct,train_s=row.train_s,selected_epoch=best.epoch,best_val_pct=best.val_pct,
                         epoch8_test_pct=row.last_test_pct if method=='SG-SNN' else np.nan,
                         to90_s=reached.iloc[0].total_s if len(reached) else np.nan))
                if method=='RSFM':
                    target=best.val_correct
                    pair.update(n_val=best.n_val,target=target,rs_total_s=best.total_s)
                else:
                    hits=g[g.val_correct>=target]
                    h=hits.iloc[0] if len(hits) else None
                    pair.update(matched=h is not None,sg_epoch=h.epoch if h is not None else np.nan,
                                sg_total_s=h.total_s if h is not None else np.nan,
                                time_ratio=h.total_s/pair['rs_total_s'] if h is not None else np.nan)
            pairs.append(pair)
        rs,sg=[r[r.method==m] for m in METHODS]
        summary.append(dict(dataset=name,rs_test=rs.test_pct.mean(),rs_sd=rs.test_pct.std(),sg_test=sg.test_pct.mean(),
                sg_sd=sg.test_pct.std(),gap_pp=rs.test_pct.mean()-sg.test_pct.mean(),rs_s=rs.train_s.mean(),
                rs_s_sd=rs.train_s.std(),sg_s=sg.train_s.mean(),sg_s_sd=sg.train_s.std(),
                full_time_ratio=sg.train_s.mean()/rs.train_s.mean(),matches=sum(z['matched'] for z in pairs[-3:])))
        if key=='MNIST':continue
        pred=pd.read_csv(BASE/'events/results'/key/'predictions.csv')
        for m in METHODS:
            g=pred[pred.method==m]
            labels=sorted(g.label.unique())
            mat=pd.crosstab(g.label,g.prediction).reindex(index=labels,columns=labels,fill_value=0)
            mat.to_csv(OUT/f'{key}_{m}_counts.csv')
            for i in labels:
                n=int(mat.loc[i].sum())
                recall.append(dict(dataset=name,method=m,label=i,n=n,correct=mat.loc[i,i],recall_pct=100*mat.loc[i,i]/n))
            if key=='Gesture':
                merged=g.merge(pd.read_csv(BASE/'events/cache/Gesture.csv')[['id','user']],on='id',validate='many_to_one')
                for u,b in merged.groupby('user'):
                    by_user.append(dict(method=m,user=u,n_clips=b.id.nunique(),accuracy=100*(b.prediction==b.label).mean()))
    tables={'overview':summary,'runs':runs,'matches':pairs,'checkpoints':pd.concat(checkpoints),
            'recall':recall,'gesture_users':by_user}
    tables={k:pd.DataFrame(v) for k,v in tables.items()}
    tables['threshold90']=tables['runs'].groupby(['dataset','method'],sort=False).agg(n_hit=('to90_s','count'),mean_s_hits=('to90_s','mean')).reset_index()
    for label,frame in tables.items():frame.to_csv(OUT/(label+'.csv'),index=False)
    return tables
if __name__=='__main__':
    a=compute()
    for k in ['overview','matches','threshold90']:print(a[k].round(4).to_string(index=False))
