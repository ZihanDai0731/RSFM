"""Check Figure 3 after rebuilding the three event caches. No PyTorch required."""
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
curves=pd.read_csv(base/'profiles/occupancy.csv')
examples=pd.read_csv(base/'profiles/windows.csv')
for task in curves.task.unique():
    with np.load(base/'events/cache'/f'{task}.npz') as f:
        a=f['a']
        d=int(f['dim'])
        train=f['split']=='train'
        y=f['y']
    ids=pd.read_csv(base/'events/cache'/f'{task}.csv')
    np.testing.assert_array_equal(ids.label,y)
    # Unpack in batches to limit memory use for N-MNIST.
    counts=np.concatenate([np.unpackbits(a[i:i+128],axis=2,count=d).sum(2)
                           for i in range(0,len(a),128)])
    prof=100*counts[train].mean(0)/d
    np.testing.assert_allclose(prof,curves[curves.task==task].occupied_pct,atol=1e-6)
    rows=examples[examples.task==task]
    idx,=np.flatnonzero(ids.id==rows.file.iloc[0])
    assert train[idx] and y[idx]==rows.label.iloc[0]
    activity=counts.sum(1).astype(float)
    selected=activity[train & (y==y[idx])]
    median=np.median(selected)
    assert abs(activity[idx]-median)==np.min(abs(selected-median))
    side=int(np.sqrt(d/2))
    img=np.unpackbits(a[idx],axis=1,count=d).reshape(3,10,side,side,2).sum((1,4))
    stored=np.array([list(map(int,v.split(','))) for v in rows.counts]).reshape(img.shape)
    np.testing.assert_array_equal(img,stored)
    print(task,'verified',round(prof.mean(),2),'%')
