"""可选：从未压缩的官方 MNIST train IDX 文件重建随包面板。用法：python rebuild_panel.py /path/to/MNIST/raw"""
from pathlib import Path
import sys
import numpy as np
root=Path(sys.argv[1])
x=np.memmap(root/'train-images-idx3-ubyte',dtype='u1',offset=16,mode='r').reshape(-1,784)
y=np.memmap(root/'train-labels-idx1-ubyte',dtype='u1',offset=8,mode='r')
assert len(x)==len(y)==60000
rng=np.random.default_rng(2026)
ids=np.stack([rng.choice(np.flatnonzero(y==i),1000,replace=False) for i in range(10)],axis=1).ravel()
np.savez_compressed('mnist_panel.npz',images=x[ids],labels=y[ids],ids=ids)
