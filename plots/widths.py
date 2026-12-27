"""Rebuild the three-panel width figure from the saved 30-width sweeps."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parents[1]/'theory/theory_runs/result'
s=pd.read_csv(base/'summary.csv').sort_values('M')
q=pd.read_csv(base/'gram_quantiles.csv').sort_values('M')
fig,axes=plt.subplots(1,3,figsize=(9,2.7),layout='constrained')
a,b,c=axes
transition=s[s.M.between(320,340)]
a.plot(transition.M,100*transition.rate,'o-',ms=3,color='#146c69')
a.set(xlabel='Hidden width M',ylabel='Full row rank (%)',title='A   Full row rank')
for name,label,col in [('ols_class','Class','#165b89'),('ols_rand','Random','#95502e')]:
    b.plot(s.M,s[name],'.-',label=label,color=col,ms=3)
b.set(yscale='log',xlabel='Hidden width M',ylabel='Relative residual',title='B   Training fit')
b.legend(frameon=False,fontsize=8)
c.fill_between(q.M.to_numpy(),100*q.q10.to_numpy(),100*q.q90.to_numpy(),color='#bbdbd4')
c.plot(q.M.to_numpy(),100*q['median'].to_numpy(),color='#146c69',marker='.',ms=3)
c.set(xlabel='Hidden width M',ylabel='Relative deviation (%)',title='C   Gram stability')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8)
out=Path(__file__).resolve().parents[1]/'generated/figures/Fig02.pdf'
fig.savefig(out,bbox_inches='tight');plt.close(fig)
print(out)
