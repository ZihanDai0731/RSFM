"""Full training X spectrum, not included in fit time. X is standardized as in ridge."""
import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='2'
import numpy as np, sys, json, time
from pathlib import Path
import scipy.linalg as la
from threadpoolctl import threadpool_limits
from data_prep import root
out=root/'results'
def spectrum(k):
 start=time.perf_counter()
 x=np.load(root/'data'/(k+'.npy'),mmap_mode='r')
 nz=np.any(x,axis=0)
 a=x[:,nz].astype('d')
 g=a.T@a;del a
 vals=la.eigvalsh(g.T,overwrite_a=True,check_finite=False,driver='evd')[::-1]
 vals=np.pad(np.maximum(vals,0),(0,x.shape[1]-len(vals)))
 p=vals[vals>0]/vals.sum()
 c=np.cumsum(p)
 s=dict(key=k,nz=int(nz.sum()),rank_rel_1e6=int((vals>1e-12*vals[0]).sum()),rank_rel_1e4=int((vals>1e-8*vals[0]).sum()),erank=float(np.exp(-p@np.log(p))),pr=float(1/(p@p)),k90=int(1+np.searchsorted(c,.9)),k99=int(1+np.searchsorted(c,.99)),top10_pct=float(100*c[9]),trace=float(vals.sum()))
 np.save(out/(k+'_lambda.npy'),vals)
 (out/(k+'.spec')).write_text(json.dumps(s,indent=2))
 print(k,s['rank_rel_1e6'],round(s['erank'],2),s['k90'],round(time.perf_counter()-start,2),flush=True)
def main():
 with threadpool_limits(2):
  while True:
   for f in sorted(out.glob('m*.json'),key=lambda x:x.stat().st_mtime):
    if not f.with_suffix('.spec').exists():spectrum(f.stem)
   if '--follow' not in sys.argv or len(list(out.glob('*.spec')))>=24:break
   time.sleep(1)
if __name__=='__main__':main()
