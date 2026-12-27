"""Make fixed 100-step Bernoulli sequences, shared by all seeds and widths."""
from pathlib import Path
import numpy as np, hashlib, urllib.request, time,os
root=Path(__file__).resolve().parent
T=100
def prepare():
 folder=root/'data';folder.mkdir(exist_ok=True)
 path=folder/'mnist.npz'
 if not path.is_file(): urllib.request.urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',path)
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
 d=np.load(path);ids=np.load(root/'split_ids.npz')
 assert not np.intersect1d(ids['train'],ids['val']).size
 for code,split in enumerate(['train','val','test'],1):
  t=time.perf_counter()
  part='train' if split!='test' else 'test'
  x=d['x_'+part][ids[split]].reshape(-1,784).astype('f')/255
  y=d['y_'+part][ids[split]]
  cnt=[]; ix=[]
  for j,idx in enumerate(range(0,len(x),64)):
   a=x[idx:idx+64]; rng=np.random.default_rng(2027+code*1000000+j)
   S=rng.random((T,*a.shape),dtype='f')<a
   S=S.transpose(1,0,2).reshape(-1,784)
   cnt.append(S.sum(1,dtype='i'))
   ix.append((np.flatnonzero(S)%784).astype(np.int16))
  p=np.r_[np.int32(0),np.cumsum(np.concatenate(cnt),dtype='i')]
  ev=np.concatenate(ix)
  print(split,len(x),len(ev),time.perf_counter()-t,flush=True)
  np.savez(folder/(split+'.npz'),p=p,ev=ev,y=y)
if __name__=='__main__':prepare()
