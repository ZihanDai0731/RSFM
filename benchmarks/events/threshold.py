from pathlib import Path
import pandas as pd
def check(dest=Path(__file__).resolve().parent/'summary'):
    dest=Path(dest)
    track=pd.read_csv(dest/'validation_log.csv')
    rows=[]
    for (dataset,seed,method),g in track.groupby(['dataset','seed','method']):
        hits=g[g.val_pct>=90]
        rows.append(dict(dataset=dataset,seed=seed,method=method,reached90=len(hits)>0,epoch90=None if hits.empty else int(hits.iloc[0].epoch),seconds90=None if hits.empty else hits.iloc[0].total_s))
    table=pd.DataFrame(rows)
    table.to_csv(dest/'threshold90.csv',index=False)
    return table.groupby(['dataset','method']).agg(hits=('reached90','sum'),mean_s_if_reached=('seconds90','mean'))
if __name__=='__main__':print(check())
