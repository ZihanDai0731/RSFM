"""Sensitivity to replacing the forced first tap by floor(T/K), with all other taps unchanged.
Shared forward pass for widths 128..2560; no cross-configuration timing comparison here.
"""
from run import *
from run import out
def grid(m):
 k=D//m
 return [j*T//k for j in range(1,k+1)]
ms=widths[1:-1]
dest=root/'interval';dest.mkdir(exist_ok=True)
def extra(seed):
 lib=build()
 w,p=param(2560,seed);par=w,p,pack(w)
 ts=sorted({t for m in ms for t in grid(m)})
 loc={m:np.array([ts.index(t) for t in grid(m)]) for m in ms}
 b_all={};r_all={};states={}
 for name in ['train','val','test']:
  ptr,ev,y=load(name)
  h={m:np.empty((len(y),D),'f') for m in ms}
  for i in range(0,len(y),64):
   n=min(64,len(y)-i)
   v=features((ptr[i*T:(i+n)*T+1],ev,y[i:i+n]),par,ts,lib).reshape(n,len(ts),2560)
   for m in ms:
    h[m][i:i+n]=v[:,loc[m],:m].reshape(n,D)
   del v
  for m in ms:
   z=h.pop(m)
   if name=='train':
    beta,bias,mean,scale,nz=solve(z,y)
    states[m]=beta,bias,mean,scale
    old=np.load(root/'data'/f'm{m}_s{seed}.npy',mmap_mode='r')
    match=np.array_equal(old[:,m:],z[:,m:])
    if lib is not None:assert match, 'Only the first block of features should change'
    del old
    r_all[m]=dict(M=m,K=D//m,seed=seed,active_cols=nz,taps=grid(m),unchanged_blocks_verified=match)
    b_all[m]={}
   else:
    beta,bias,mean,scale=states[m]
    z-=mean;z/=scale
   pred=(z@beta+bias).argmax(1).astype('B')
   r_all[m][name+'_pct']=100*int((pred==y).sum())/len(y)
   if name!='train':b_all[m][name]=pred
   del z
  print('grid',seed,name,[r_all[m][name+'_pct'] for m in ms],flush=True)
 for m in ms:
  k=f'm{m}_s{seed}'
  np.savez_compressed(dest/(k+'_pred.npz'),**b_all[m])
  (dest/(k+'.json')).write_text(json.dumps(r_all[m],indent=2))
if __name__=='__main__':
 with threadpool_limits(NT):
  for s in seeds:
   if '--follow' in sys.argv:
    while not all((out/f'm{m}_s{s}.json').exists() for m in ms):time.sleep(2)
   if not all((dest/f'm{m}_s{s}.json').exists() for m in ms):extra(s)
