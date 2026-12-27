"""MNIST. Every timed fit runs in a clean child. Input encoding is cached."""
import os
NT=int(os.environ.get('MK_THREADS',6))
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]=str(NT)
import sys, time, json, ctypes as ct, subprocess, platform
from pathlib import Path
import numpy as np, scipy, scipy.linalg as la
from threadpoolctl import threadpool_limits
from data_prep import root,T,prepare
D=5120;seeds=[11,22,33]; widths=[64,128,256,512,1024,2560,5120]
out=root/'results';out.mkdir(exist_ok=True)
clock=time.perf_counter
def build():
 f=root/'lif.so'
 if sys.platform.startswith('linux') and not os.environ.get('PURE_NUMPY'):
  if not f.is_file() or (root/'lif.c').stat().st_mtime>f.stat().st_mtime:
   subprocess.run(['gcc','-O3','-fopenmp','-march=native','-mprefer-vector-width=512','-ffp-contract=off','-shared','-fPIC',str(root/'lif.c'),'-o',str(f)],check=True)
  dll=ct.CDLL(str(f));dll.forward.argtypes=[ct.c_int]*5+[ct.c_void_p]*7;dll.forward.restype=None
  return dll
 return None
def param(m,seed):
 # Independent streams for W and each LIF parameter, preserving prefixes.
 r=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
 w=r[0].standard_normal((m,784),dtype='f')*np.float32(.3)
 syn=r[1].uniform(2,10,m).astype('f');mem=r[2].uniform(10,30,m).astype('f')
 p=np.array([1-1/syn,1/mem,r[3].uniform(.5,1.5,m)],dtype='f')
 return w,p
def times(m,late=False):
 k=D//m
 return [100 if late else 1]+[j*T//k for j in range(2,k+1)]
def load(split):
 with np.load(root/'data'/(split+'.npz')) as x:return tuple(x[s] for s in ['p','ev','y'])
def numpy_ref(batch,w,p,ts):
 ptr,ev,y=batch;n=len(y);m=len(w)
 H=np.empty((n,m*len(ts)),dtype='f')
 for a in range(0,n,64):
  b=min(n,a+64);z=np.zeros((b-a,m),'f');I=z.copy();v=z.copy();sp=z.copy()
  ix=ptr[a*T:b*T+1]; x=np.zeros(((b-a)*T,784),'f')
  x[np.repeat(np.arange(len(x)),np.diff(ix)),ev[ix[0]:ix[-1]]]=1
  drives=(x@w.T).reshape(b-a,T,m)
  for t in range(T):
   I=p[0]*I+drives[:,t]; v=v+(I-v)*p[1]*(1-sp)
   sp=(v>=p[2]).astype('f');v[sp>0]=0;z=.9*z+sp
   if t+1 in ts:
    j=ts.index(t+1); H[a:b,j*m:(j+1)*m]=z
 return H
def pack(w):return np.concatenate([w[i:i+256].T.copy().ravel() for i in range(0,len(w),256)])
def features(batch,par,ts,lib):
 w,p,packed=par
 if lib is None:return numpy_ref(batch,w,p,ts)
 ptr,ev,y=batch;n=len(y);m=len(w)
 H=np.empty((n,m*len(ts)),dtype='f');taps=np.full(T,-1,'i');taps[np.array(ts)-1]=np.arange(len(ts))
 lib.forward(n,m,len(ts),T,NT,*[a.ctypes.data for a in (ptr,ev,packed,p,taps,H)],None)
 return H
def solve(h,y):
 n,d=h.shape;mean=h.mean(0,dtype='d').astype('f')
 h-=mean
 std=np.sqrt(np.einsum('ij,ij->j',h,h,dtype='d')/n)
 nz=int((std>0).sum());scale=(np.where(std>0,std,1.)*np.sqrt(d)).astype('f')
 h/=scale
 xb=h.mean(0);h-=xb
 Y=np.eye(10,dtype='f')[y]*2-1;yb=Y.mean(0);Y-=yb
 g=h.T@h; g.flat[::d+1]+=1
 beta=la.cho_solve(la.cho_factor(g.T,lower=True,overwrite_a=True,check_finite=False),h.T@Y,check_finite=False)
 bias=yb-xb@beta
 return (beta,bias,mean,scale,nz)
def run(m,seed,late=False):
 lib=build()
 tr=load('train');ts=times(m,late)
 w0,p0=param(64,seed)
 small=(tr[0][:8*T+1],tr[1],tr[2][:8])
 _=features(small,(w0,p0,pack(w0)),times(64),lib)
 _=np.ones((512,512),'f')@np.ones((512,512),'f')
 t=clock();w,p=param(m,seed);par=w,p,pack(w)
 h=features(tr,par,ts,lib); t1=clock()
 beta,bias,mean,scale,nz=solve(h,tr[2]);t2=clock()
 try:
  import resource
  rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
 except ImportError:rss=None
 key=f'm{m}_s{seed}'+('_end' if late else '')
 rec=dict(key=key,M=m,K=len(ts),seed=seed,schedule='end' if late else 'first',taps=ts,active_cols=nz,feature_s=t1-t,readout_s=t2-t1,train_s=t2-t,train_peak_rss_mib=rss,threads=NT,backend='C' if lib else 'numpy')
 z=h@beta+bias
 rec['train_pct']=float(np.mean(z.argmax(1)==tr[2])*100)
 if os.environ.get('KEEP_X','1')=='1':np.save(root/'data'/(key+'.npy'),h)
 del h,tr
 pred={}
 for split in ['val','test']:
  batch=load(split);st=clock()
  x=features(batch,par,ts,lib);x-=mean;x/=scale
  scores=x@beta+bias; pred[split]=scores.argmax(1).astype('B')
  rec[split+'_s']=clock()-st
  rec[split+'_correct']=int((pred[split]==batch[2]).sum())
  rec[split+'_pct']=100*rec[split+'_correct']/len(scores)
  del x,batch
 np.savez_compressed(out/(key+'_pred.npz'),**pred)
 (out/(key+'.json')).write_text(json.dumps(rec,indent=2))
 print(key,'val/test',rec['val_pct'],rec['test_pct'],'nonconstant',nz,'train/val/test s',*[round(rec[a+'_s'],2) for a in ['train','val','test']],flush=True)
def main():
 if len(sys.argv)>1 and sys.argv[1]=='one':
  with threadpool_limits(NT):run(int(sys.argv[2]),int(sys.argv[3]),bool(int(sys.argv[4])))
  return
 if not (root/'data/test.npz').exists():prepare()
 build()
 order=[]
 for seed in seeds:
  cases=[(m,seed,0) for m in widths]+[(5120,seed,1)]
  np.random.default_rng(seed+1200).shuffle(cases)
  order+=cases
 (out/'order.json').write_text(json.dumps(order))
 for m,s,l in order:
  f=out/(f'm{m}_s{s}'+('_end' if l else '')+'.json')
  if not f.exists():subprocess.run([sys.executable,__file__,'one',str(m),str(s),str(l)],check=True)
if __name__=='__main__':main()
