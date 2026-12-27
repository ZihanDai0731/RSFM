import pandas as pd,numpy as np
from pathlib import Path
s=Path(__file__).resolve().parent/'archive'
d=s.parents[1]/'generated'
d.mkdir(exist_ok=True)
order=[];static=[]
for j in range(3):
 def predictions(task):
  return pd.read_csv(s/task/f'repeat_{j}_level_0/predictions.csv')
 o=predictions('order')
 assert len(o)==2000 and (o.y==(o.pattern<2)).all()
 for k in ['ELM','RanSNN','RanSNN_fixed','reset_z','reset_all']:
  pivot=o.pivot(index='group',columns='pattern',values=k+'_margin')
  assert pivot.shape==(500,4) and not pivot.isna().any().any()
  a=pivot.rename(columns={0:'AB_AB',1:'BA_BA',2:'AB_BA',3:'BA_AB'})
  a['delta']=(pivot[0]+pivot[1]-pivot[2]-pivot[3])/4
  a['all_four']=((pivot[0]>1e-12)&(pivot[1]>1e-12)&(pivot[2]<=1e-12)&(pivot[3]<=1e-12)).astype(int)
  order.append(a.reset_index().assign(repeat=j,model=k))
 b=predictions('static')
 rng=np.random.default_rng(np.random.SeedSequence([2026+j,3]))
 centers=np.array([[.2,.2],[.8,.8],[.2,.8],[.8,.2]],dtype='f')
 cl=np.repeat(np.arange(4),500);x=centers[cl]+rng.uniform(-.05,.05,(2000,2)).astype('f')
 p=rng.permutation(2000)
 assert np.array_equal(b.y,(cl[p]<2)) and np.array_equal(b.id,np.arange(800,2800))
 static.append(b.assign(repeat=j,x1=x[p,0],x2=x[p,1]))
a=pd.concat(order,ignore_index=True)
a.to_csv(d/'order_margins.csv',index=False)
b=pd.concat(static,ignore_index=True)
b.to_csv(d/'static_predictions.csv',index=False)
print(a.groupby('model').agg({'all_four':['sum','mean'],'delta':['median','min','max']}))
print(a.groupby(['model','repeat']).all_four.sum())
print(b.groupby(['repeat','y']).RanSNN.mean())
for task in ['static','order','sync']:
 (d/(task+'_config.json')).write_bytes((s/task/'config.json').read_bytes())
