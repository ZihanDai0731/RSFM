"""Recompute the paper's numerical checks from the archived records, offline."""
from pathlib import Path
import sys
import hashlib
import runpy
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("Run without -O so that all consistency checks execute.")
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'generated'
OUT.mkdir(exist_ok=True)
A=ROOT/'ablation'
B=ROOT/'benchmarks'
T=ROOT/'theory/theory_runs/result'

def check_records():
    manifest=ROOT/'records.sha256'
    lines=manifest.read_text().splitlines()
    for line in lines:
        expected,key=line.split('  ',1)
        if hashlib.sha256((ROOT/key).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Archived record changed: {key}')
    print(f'Archived files verified: {len(lines)}')

def benchmarks():
    sys.path.insert(0,str(B))
    import audit
    audit.OUT=OUT/'benchmarks'
    tables=audit.compute()
    for p in (B/'output').glob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(audit.OUT/p.name),
                                      check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-8)
    df=tables['overview']
    assert len(tables['runs'])==24 and len(tables['checkpoints'])==108
    assert df.full_time_ratio.round(2).tolist()==[15.30,10.90,13.93,27.00]
    paired=tables['matches']
    both=paired[paired.matched]
    assert len(paired)==12 and len(both)==10 and (both.rs_total_s<both.sg_total_s).all()
    rows=[]
    for key,name in list(audit.NAMES.items())[1:]:
        z=pd.read_csv(B/'events/results'/key/'predictions.csv')
        if key=='POKER':
            assert (z.label==z.last_prediction).all()
        p=z.pivot(index=['seed','id','label'],columns='method',values='prediction').reset_index()
        for seed in [11,22,33,0]:
            g=p[p.seed==seed] if seed else p
            r=g.RSFM==g.label
            s=g['SG-SNN']==g.label
            rows.append([name,seed,len(g),(r&s).sum(),(r&~s).sum(),(~r&s).sum(),(~r&~s).sum()])
    ref=pd.read_csv(B/'profiles/paired_correctness.csv')
    new=pd.DataFrame(rows,columns=ref.columns)
    pd.testing.assert_frame_equal(new,ref)
    new.to_csv(OUT/'paired_correctness.csv',index=False)
    print(df[['dataset','rs_test','sg_test','rs_s','sg_s','full_time_ratio']].round(4).to_string(index=False))
    print('24 runs, 108 checkpoints. RSFM earlier in 10/10 matched pairs, 2 unmatched.')

def theory():
    x=pd.read_csv(T/'trials.csv')
    g=x.groupby('M')
    s=pd.read_csv(T/'summary.csv').set_index('M')
    assert len(x)==960 and len(s)==30 and (g.rep.nunique()==32).all()
    assert (x.full==(x['rank']==1000)).all()
    assert np.array_equal(g.full.sum(),s.success)
    med=g[['rank','ols_class','ols_rand','gram_op','gram_frob','param_error']].median()
    np.testing.assert_allclose(med,s[med.columns])
    med['success']=g.full.sum()
    med.to_csv(OUT/'widths.csv')
    q=g.gram_op.quantile([.1,.5,.9]).unstack()
    np.testing.assert_allclose(q,pd.read_csv(T/'gram_quantiles.csv').set_index('M'))
    print('Theory: 30 widths x 32 draws, ranks, residuals and Gram errors checked.')

def ablation():
    q=pd.read_csv(A/'compare_runs.csv')
    assert len(q)==42 and (q.M*q.K==5120).all() and len(q.drop_duplicates(['M','seed','taps']))==39
    p=pd.read_csv(A/'predictions.csv')
    key=['M','seed','schedule']
    rates=p.assign(ok=p.predict==p.label).groupby(key).ok.mean()*100
    np.testing.assert_allclose(rates.sort_index(),q.set_index(key).test_pct.sort_index())
    f=pd.read_csv(A/'first_step.csv')
    assert np.isclose(f.silent_train_images.mean()/100,19.42)
    for row in pd.read_csv(A/'runs.csv').itertuples():
        v=np.load(A/'results'/(row.key+'_lambda.npy'))
        g=v[v>0]/v.sum()
        assert (v>1e-12*v[0]).sum()==row.rank_rel_1e6
        assert np.isclose(np.exp(-g@np.log(g)),row.erank)
    q.groupby(['M','K','schedule']).test_pct.agg(['mean','std']).to_csv(OUT/'ablation.csv')
    print('Ablation: 39 distinct fits, 42 schedule entries, 24 spectra checked.')

def toys():
    frames=[]
    for task in ['static','sync','order']:
        base=ROOT/'toys/archive'/task
        s=pd.read_csv(base/'scores.csv')
        for (rep,level),rows in s.groupby(['repeat','level']):
            records=pd.read_csv(base/f'repeat_{rep}_level_{level}/predictions.csv')
            assert len(records)==2000
            for r in rows.itertuples():
                assert np.isclose((records[r.method]==records.y).mean(),r.accuracy)
        frames.append(s.assign(task=task))
    score=pd.concat(frames)
    score['pct']=score.accuracy*100
    score.groupby(['task','level','method']).pct.agg(['mean','std']).to_csv(OUT/'toys.csv')
    runpy.run_path(str(ROOT/'toys/toy_data.py'))
    o=pd.read_csv(OUT/'order_margins.csv')
    assert o.groupby('model').all_four.sum().to_dict()==dict(ELM=1093,RanSNN=1482,RanSNN_fixed=1432,reset_z=1434,reset_all=0)
    print('Toy tasks: predictions, accuracies and temporal-order quartets checked.')

def extended():
    reader=runpy.run_path(str(ROOT/'extended/compare_validation.py'))
    p=pd.DataFrame(row for folder in reader['folders'] for row in reader['read_pairs'](folder))
    assert len(p)==12
    x=p.groupby('M').ratio.mean().round(2)
    assert x.tolist()==[1.31,.90,1.27,.59]
    p.to_csv(OUT/'validation_pairs.csv',index=False)
    print('Supplement S6, mean paired time ratios:',x.to_dict())

if __name__=='__main__':
    check_records()
    benchmarks()
    theory()
    ablation()
    toys()
    extended()
    print('All offline checks passed. Outputs are in generated/.')
