"""Download only the chosen datasets for a fresh training run, with integrity checks."""
from pathlib import Path
import hashlib,sys,urllib.request,shutil
base=Path(__file__).resolve().parent/'data'
urls={
'POKER': [('pips_'+s+'.tar.gz','https://raw.githubusercontent.com/neuromorphs/tonic/develop/tonic/datasets/pips_'+s+'.tar.gz',h) for s,h in [('train','412bcfb96826e4fcb290558e8c150aae'),('test','eef2bf7d0d3defae89a6fa98b07c17af')]],
'Gesture':[('ibmGestureTrain.tar.gz','https://ndownloader.figshare.com/files/38022171','3a8f0d4120a166bac7591f77409cb105'),('ibmGestureTest.tar.gz','https://ndownloader.figshare.com/files/38020584','56070e45dadaa85fff82e0fbfbc06de5')],
'NMNIST':[('kag.zip','https://www.kaggle.com/api/v1/datasets/download/khoahongg/n-mnist','ba804e9dc9da5523d5e6f32693311b707593d7ccf8e9c46b958cd2eda9d6a56a')]}
def download(task):
    base.mkdir(exist_ok=True)
    for name,url,expected in urls[task]:
        dest=base/name
        temp=dest if dest.exists() else dest.with_suffix('.part')
        if not dest.exists():
            print('Downloading',name,flush=True)
            with urllib.request.urlopen(url,timeout=180) as src, temp.open('wb') as f:shutil.copyfileobj(src,f,1024*1024)
        with temp.open('rb') as f:got=hashlib.file_digest(f,'md5' if len(expected)==32 else 'sha256').hexdigest()
        if got!=expected:raise ValueError(f'File checksum differs for {name}. Check the data release before use.')
        if temp!=dest:temp.replace(dest)
        print('Verified',name)
if __name__=='__main__':
    for task in sys.argv[1:] or urls:download(task)
