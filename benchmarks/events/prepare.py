"""Convert local event archives to binary occupancy tensors and record sample-level splits."""
from pathlib import Path
import sys, numpy as np, pandas as pd, tarfile, zipfile, hashlib, io, re
BASE=Path(__file__).resolve().parent
RAW=BASE/'data'
OUT=BASE/'cache'
T=30
def encode(t,x,y,p,side):
    assert min(x.min(),y.min(),p.min())>=0 and max(x.max(),y.max())<side and p.max()<=1
    keep=(t>=0)&(t<T)
    a=np.zeros((T,side*side*2),dtype=bool)
    a[t[keep],((y*side+x)*2+p)[keep]]=1
    return np.packbits(a,axis=1)
def save(name,side,rows,spikes):
    df=pd.DataFrame(rows,columns=['id','label','user','split'])
    assert not df.id.duplicated().any()
    assert len(rows)==len(spikes)
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(2026)
    ix=np.concatenate([rng.permutation(np.flatnonzero(df.split==s)) for s in ['train','val','test']])
    df=df.iloc[ix].reset_index(drop=True)
    packed=np.stack(spikes)[ix]
    print(name,len(df),pd.crosstab(df.label,df.split),flush=True)
    df.to_csv(OUT/(name+'.csv'),index=False)
    np.savez_compressed(OUT/(name+'.npz'),a=packed,y=df.label.values,dim=side*side*2,split=df.split.to_numpy(dtype='U5'))
def poker():
    rows=[];ss=[];rng=np.random.default_rng(2026)
    for split in ['train','test']:
        path=RAW/('pips_'+split+'.tar.gz')
        assert hashlib.md5(path.read_bytes()).hexdigest() in ['412bcfb96826e4fcb290558e8c150aae','eef2bf7d0d3defae89a6fa98b07c17af']
        with tarfile.open(path) as arc:
            for m in sorted(arc.getmembers(),key=lambda m:m.name):
                if not m.name.endswith('.npy'):continue
                t,x,y,p=np.load(io.BytesIO(arc.extractfile(m).read()),allow_pickle=False).astype('int64').T
                b=np.minimum(T-1,(t-t.min())*T//(t.max()-t.min()))
                rows.append([m.name,['cl','he','di','sp'].index(m.name.split('/')[-2]),-1,split])
                ss.append(encode(b,x,y,p,35))
    assert len(rows)==68
    for j in range(4):
        for i in rng.choice([i for i,r in enumerate(rows) if r[1]==j and r[-1]=='train'],2,replace=False):rows[i][-1]='val'
    save('POKER',35,rows,ss)
def nmnist():
    rows=[];ss=[];rng=np.random.default_rng(2026)
    with zipfile.ZipFile(RAW/'kag.zip') as arc:
        files=[f for f in arc.namelist() if f.lower().endswith('.bin') and not Path(f).name.startswith('.')]
        assert len(files)==70000, len(files)
        for split in ['train','test']:
            for j in range(10):
                pool=sorted(f for f in files if split in f.lower().split('/') and f.split('/')[-2]==str(j))
                for k,f in enumerate(rng.choice(pool,1300 if split=='train' else 200,replace=False)):
                    v=np.frombuffer(arc.read(f),dtype=np.uint8).reshape(-1,5).astype('int64')
                    x,y,h,m,l=v.T
                    t=((h&127)<<16)+(m<<8)+l+np.cumsum(y==240)*8192
                    ok=y!=240
                    rows.append([str(f),j,-1,'val' if k>=1000 else split])
                    ss.append(encode(t[ok]//10000,x[ok]//2,y[ok]//2,h[ok]>>7,17))
    save('NMNIST',17,rows,ss)
def gesture():
    rows=[];ss=[]
    for split,md in [('Train','3a8f0d4120a166bac7591f77409cb105'),('Test','56070e45dadaa85fff82e0fbfbc06de5')]:
        path=RAW/('ibmGesture'+split+'.tar.gz')
        with path.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==md
        with tarfile.open(path,'r|gz',bufsize=1024*1024) as arc:
            for m in arc:
                if not m.name.endswith('.npy'):continue
                user=int(re.search(r'user(\d+)',m.name)[1])
                a=np.load(io.BytesIO(arc.extractfile(m).read()),allow_pickle=False)
                a=a[a[:,3]<1500]
                x,y,p,t=a.astype(np.int64).T
                rows.append([m.name,int(Path(m.name).stem),user,split.lower()])
                ss.append(encode(t//50,x//4,y//4,p,32))
                if len(rows)%200==0:print('DVS records',len(rows),flush=True)
    train=sorted({r[2] for r in rows if r[-1]=='train'})
    test=sorted({r[2] for r in rows if r[-1]=='test'})
    assert not set(train)&set(test) and len(train)==23 and len(test)==6
    for r in rows:
        if r[2] in train[-3:]:r[-1]='val'
    print('subjects',train,test)
    save('Gesture',32,rows,ss)
if __name__=='__main__':
    if len(sys.argv)>1: RAW=Path(sys.argv[1])
    for k in (sys.argv[2:] or ['POKER','NMNIST','Gesture']):{'POKER':poker,'NMNIST':nmnist,'Gesture':gesture}[k]()
