"""Training label alignment and first-step sparsity, computed after fitting."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,csv,time,sys
from pathlib import Path
root=Path(__file__).resolve().parent
res=root/'results'
def main():
 y=np.load(root/'labels.npz')['train']
 Y=np.eye(10)[y];Y-=Y.mean(0)
 stats=[];first=[];bins=[]
 for file in sorted(res.glob('*.spec')):
  key=file.stem;a=json.loads(file.with_suffix('.json').read_text())
  x=np.load(root/'data'/(key+'.npy'),mmap_mode='r')
  ev=np.load(res/(key+'_lambda.npy'))
  C=sum(x[i:i+500].astype('d').T@Y[i:i+500] for i in range(0,len(x),500))
  cka=np.linalg.norm(C)**2/(np.linalg.norm(ev)*np.linalg.norm(Y.T@Y))
  stats.append([key,a['M'],a['K'],a['seed'],a['schedule'],cka])
  if a['M']==5120 and a['schedule']=='first':
   # First filtered state is binary. Test the reconstructed sign against direct spikes in verify_first.py.
   active=x>0
   n=active.sum(1)
   bins.extend([[a["seed"],i,int(v)] for i,v in enumerate(np.bincount(np.minimum(n,20),minlength=21))])
   first.append([a['seed'],active.any(0).sum(),(n==0).sum(),n.mean(),np.median(n),active.mean()*100])
   del active
  del x
 for name,head,rows in [('first_hist','seed count_clipped_at_20 nimages',bins),('alignment','key M K seed schedule cka',stats),('first_step','seed varying_neurons silent_train_images mean_spikes median_spikes spike_pct',first)]:
  with open(root/(name+'.csv'),'w',newline='') as f:
   w=csv.writer(f);w.writerow(head.split());w.writerows(rows)
if __name__=='__main__':main()
