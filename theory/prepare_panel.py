"""Build the balanced MNIST panel from Keras MNIST, checking source and index order."""
from pathlib import Path
import argparse, hashlib, json, urllib.request
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('--mnist',type=Path,help='Existing Keras mnist.npz')
args=parser.parse_args()
root=Path(__file__).resolve().parent
p=args.mnist or root.parent/'generated'/'mnist.npz'
if not args.mnist and not p.exists():
    p.parent.mkdir(parents=True,exist_ok=True)
    urllib.request.urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',p)
if hashlib.sha256(p.read_bytes()).hexdigest()!='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1':
    raise ValueError('MNIST file differs from the reference dataset')
with np.load(p) as f:
    x,y=f['x_train'].reshape(-1,784),f['y_train']
rng=np.random.default_rng(2026)
ids=np.stack([rng.choice(np.flatnonzero(y==i),1000,replace=False) for i in range(10)],axis=1).ravel()
expected=json.loads((root/'theory_runs/result/panel.json').read_text())['ids']
np.testing.assert_array_equal(ids[:len(expected)],expected)
np.savez_compressed(root/'mnist_panel.npz',images=x[ids],labels=y[ids],ids=ids)
print('Prepared 10,000 MNIST images, including the fixed panel of 1,000.')
