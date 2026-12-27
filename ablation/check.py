"""Cross-check the optimized forward map, feature alignment and the archived split."""
from run import *
def main():
 a=np.load(root/'split_ids.npz');r=np.random.default_rng(2026)
 p=r.permutation(60000)
 assert np.array_equal(a['train'],p[:10000]) and np.array_equal(a['val'],p[-5000:-2000]) and np.array_equal(a['test'],r.permutation(10000)[:2000])
 lib=build();x=load('train')
 small=(x[0][:8*T+1],x[1],x[2][:8]); large=param(5120,11)
 rows={}
 for m in widths:
  w,p=param(m,11);n=D//m
  assert np.array_equal(w,large[0][:m]) and np.array_equal(p,large[1][:,:m])
  ts=times(m);assert len(set(ts))==n and ts[0]==1
  h1=features(small,(w,p,pack(w)),ts,lib)
  h2=numpy_ref(small,w,p,ts)
  assert np.allclose(h1,h2,atol=1.e-5)
  rows[str(m)]=float(abs(h1-h2).max())
  if m==5120:
   h1=features(small,(w,p,pack(w)),[100],lib)
   h2=numpy_ref(small,w,p,[100]);assert np.allclose(h1,h2,atol=1.e-5)
   rows['5120_last']=float(abs(h1-h2).max())
 print(rows)
 print('Split, prefixes, and feature checks passed.')
if __name__=='__main__':main()
