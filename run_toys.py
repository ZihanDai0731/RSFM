"""Run the paper notebooks, with new outputs under generated/toy_v3_runs."""
import argparse, json, os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

root=Path(__file__).resolve().parent
names={'static':'01','sync':'02','order':'03'}
parser=argparse.ArgumentParser()
parser.add_argument('task',choices=[*names,'all'],default='all',nargs='?')
task=parser.parse_args().task
work=root/'generated'
work.mkdir(exist_ok=True)
os.chdir(work)
for name in (names if task=='all' else [task]):
    src=next((root/'toys').glob(names[name]+'*.ipynb'))
    ns={'__name__':'__main__'}
    for idx,cell in enumerate(json.loads(src.read_text(encoding='utf-8'))['cells']):
        if cell['cell_type']=='code':
            exec(compile(''.join(cell['source']),f'{src.name}:cell{idx+1}','exec'),ns)
    plt.close('all')
    cols=['repeat','level','method']
    def scores(path):
        return pd.read_csv(path/'scores.csv').set_index(cols).accuracy.sort_index()
    path=Path(ns['out'])
    print('New results:',path.resolve())
    pd.testing.assert_series_equal(scores(path),scores(root/'toys/archive'/name),check_exact=False,rtol=0,atol=1e-9)
    print(f'{name}: all archived test accuracies reproduced.',flush=True)
