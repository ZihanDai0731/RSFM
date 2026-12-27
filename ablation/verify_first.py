"""Re-evaluate step one directly, without recurrent simulation."""
from run import *
def verify():
 x=load('train'); idx=x[0];ev=x[1];n=len(x[2]);xx=np.zeros((n,784),'f')
 for i in range(n):xx[i,ev[idx[i*T]:idx[i*T+1]]]=1
 for seed in seeds:
  w,p=param(5120,seed)
  z=((xx@w.T)*p[1] >= p[2]);assert not z.all(0).any()
  h=np.load(root/'data'/f'm5120_s{seed}.npy',mmap_mode='r')
  assert np.array_equal(z,h>0)
  print(seed,z.any(0).sum(),np.sum(~z.any(1)),z.sum(1).mean())
  del h,z
if __name__=='__main__':verify()
