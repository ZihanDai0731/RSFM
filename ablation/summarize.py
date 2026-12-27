"""Recreate tidy outputs from measurements, including paired test predictions."""
from pathlib import Path
import numpy as np,pandas as pd,json
root=Path(__file__).resolve().parent
out=root/'results';alt=root/'interval'
def read(p):return json.loads(p.read_text())
def save(frame,name):
 frame.to_csv(root/name,encoding='utf-8-sig',index=False,float_format='%.9g')
def main():
 data=[];taps=[];a=[];pr=[];windows=[];audit=[]
 ids=np.load(root/'split_ids.npz')['test']
 if not (root/'labels.npz').exists():
  np.savez(root/'labels.npz',**{s:np.load(root/'data'/(s+'.npz'))['y'] for s in ['train','val','test']})
 y=np.load(root/'labels.npz')
 for f in sorted(out.glob('m*.json')):
  r=read(f)
  if not f.with_suffix('.spec').exists():continue
  r.update(read(f.with_suffix('.spec')))
  assert r['nz']==r['active_cols']
  m=r['M'];seed=r['seed'];key=f.stem
  r['taps']=' '.join(map(str,r['taps']))
  xfile=root/'data'/(key+'.npy')
  if xfile.exists():
   x=np.load(xfile,mmap_mode='r')
   cnt=np.any(x,axis=0).reshape(-1,m).sum(1)
   for t,n in zip(r['taps'].split(),cnt):windows.append(dict(key=key,M=m,seed=seed,step=int(t),active_cols=int(n),active_pct=100*n/m))
   del x
  data.append(r)
  sources=[]
  if r['schedule']=='first':
   sources.append(('forced',r,out))
   if m==64:sources.append(('grid',r,out))
   if (alt/f.name).exists():sources.append(('grid',read(alt/f.name),alt))
  else:sources.append(('grid',r,out))
  for mode,stats,folder in sources:
   pred=np.load(folder/(key+'_pred.npz'))
   for s in ['val','test']:assert abs(np.mean(pred[s]==y[s])*100-stats[s+'_pct'])<1e-7
   zz={k:stats[k] for k in ['M','K','seed','train_pct','val_pct','test_pct','active_cols']}
   tt=stats['taps']
   if type(tt)==list:tt=' '.join(map(str,tt))
   a.append(dict(schedule=mode,**zz,taps=tt))
   pr.append(pd.DataFrame(dict(schedule=mode,M=m,seed=seed,test_id=ids,label=y['test'],predict=pred['test'])))
 df=pd.DataFrame(data).sort_values(['schedule','M','seed'],ascending=[False,True,True])
 if windows:save(pd.DataFrame(windows),'tap_activity.csv')
 save(df,'runs.csv')
 ct=pd.DataFrame(a).sort_values(['schedule','M','seed']);save(ct,'compare_runs.csv')
 P=pd.concat(pr,ignore_index=True);save(P,'predictions.csv')
 def agg(d,ks):
  gr=d.groupby(['M','K','schedule'],sort=True)
  summary=gr[ks].agg(['mean','std'])
  summary.columns=['_'.join(x) for x in summary.columns]
  return summary.reset_index()
 cols=['train_pct','val_pct','test_pct','active_cols','rank_rel_1e6','erank','pr','k90','k99','top10_pct','feature_s','readout_s','train_s','train_peak_rss_mib']
 save(agg(df,cols),'summary.csv')
 save(agg(ct,cols[:4]),'comparison.csv')
 print(agg(ct,cols[:4]).round(3).to_string(index=False))
 if len(df)==24 and len(ct)==42:
  assert not ct.duplicated(['schedule','M','seed']).any()
  for m in sorted(P.M.unique()):
   for s in [11,22,33]:
    b=P[(P.M==m)&(P.seed==s)]
    z=b.pivot(index='test_id',columns='schedule',values='predict')
    lab=b[b.schedule=='forced'].set_index('test_id').label
    fw=z.forced==lab.loc[z.index];gw=z.grid==lab.loc[z.index]
    audit.append(dict(M=m,seed=s,both=(fw&gw).sum(),forced_only=(fw&~gw).sum(),grid_only=(~fw&gw).sum(),neither=(~fw&~gw).sum(),delta_pp=(gw.sum()-fw.sum())/20))
  save(pd.DataFrame(audit),'paired.csv')
if __name__=='__main__':main()
