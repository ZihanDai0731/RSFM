"""Apply the paper’s per-seed validation target and training+validation clock to all saved runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
folders = [ROOT / f'M{width}' for width in (128,1024,2000,3000)]

def read_pairs(folder):
    cfg = json.loads((folder/'config.json').read_text(encoding='utf-8-sig'))['config']
    checkpoints = pd.read_csv(folder/'checkpoints.csv')
    n = cfg['n_val']
    rows = []
    for seed, group in checkpoints.groupby('seed'):
        rsfm = group[group.method.isin(['RSFM','RanSNN'])]
        sg = group[group.method.eq('SG-SNN')].sort_values('epoch')
        assert len(rsfm)==1 and not sg.epoch.duplicated().any()
        rsfm = rsfm.iloc[0]
        target = int(round(rsfm.val_acc*n))
        counts = np.rint(sg.val_acc*n)
        assert abs(rsfm.val_acc*n-target)<1e-7 and np.max(np.abs(counts-sg.val_acc*n))<1e-7
        matches = sg[counts >= target]
        first = matches.iloc[0] if len(matches) else None
        rows.append(dict(source=folder.name,M=cfg['M'],L=cfg['steps'],K=cfg['n_taps'],
                         seed=seed,n_val=n,target_correct=target,rs_time=rsfm.train_val_s,
                         sg_epoch=first.epoch if first is not None else np.nan,
                         sg_time=first.train_val_s if first is not None else np.nan,
                         ratio=first.train_val_s/rsfm.train_val_s if first is not None else np.nan))
    return rows

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Compare validation times from saved runs.')
    parser.add_argument('run_dirs',nargs='*',type=Path,help='Fresh folders with config.json and checkpoints.csv')
    args=parser.parse_args()
    if args.run_dirs:
        folders=args.run_dirs
    output = ROOT.parent/'generated'
    output.mkdir(exist_ok=True)
    pairs = pd.DataFrame(row for folder in folders for row in read_pairs(folder))
    pairs.to_csv(output/('fresh_pairs.csv' if args.run_dirs else 'validation_pairs.csv'),index=False)
    print(pairs.groupby(['M','L','K'],sort=False).ratio.agg(['count','mean']).round(3))
