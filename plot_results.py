"""Offline plot reproductions. The numerical panels follow manuscript numbering."""
from pathlib import Path
import os, sys, subprocess
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from verify import ROOT, B, A, OUT

os.environ['MPLBACKEND']='Agg'
subprocess.run([sys.executable,str(ROOT/'verify.py')],check=True)
figdir=OUT/'figures'
figdir.mkdir(exist_ok=True)
for script in ['widths','profiles','xor']:
    subprocess.run([sys.executable,str(ROOT/'plots'/f'{script}.py')],check=True)
def save(fig,number):
    if number:
        fig.savefig(figdir/f'Fig{number:02d}.pdf',bbox_inches='tight',pad_inches=.1)
    plt.close(fig)

sys.path.insert(0,str(B))
import plots as mainplots
mainplots.OUT=OUT/'benchmarks'
def main_save(fig,key):
    # Legacy report scripts also draw plots omitted from the manuscript.
    mapping={2:5,3:6,4:8,5:10,6:7,7:9,8:11,10:12,11:4}
    save(fig,mapping.get(int(key.split('_')[0])))
mainplots.save=main_save
tables={name:pd.read_csv(mainplots.OUT/(name+'.csv'))
        for name in ['runs','overview','matches','checkpoints','recall','gesture_users']}
mainplots.curves(tables)
mainplots.errors(tables)
mainplots.budget(tables)
teal,rust,navy='#00796e','#bd4b23','#19334b'
fig,axes=plt.subplots(2,2,figsize=(9,5),layout='constrained')
for ax,(name,g) in zip(axes.flat,tables['matches'].groupby('dataset',sort=False)):
    for i,row in enumerate(g.itertuples()):
        end=row.sg_total_s
        if not row.matched:
            t=tables['checkpoints']
            end=t[(t.dataset==name)&(t.seed==row.seed)&(t.method=='SG-SNN')].total_s.max()
        ax.plot([row.rs_total_s,end],[i,i],ls='-' if row.matched else '--',color='#96A4B1')
        ax.plot(row.rs_total_s,i,'D',color=teal,label='RSFM')
        ax.plot(end,i,'o' if row.matched else '^',color=rust,mfc=rust if row.matched else 'white',label='SG-SNN')
    ax.set_yticks([0,1,2],['Seed 11','Seed 22','Seed 33'])
    ax.set_ylim(2.5,-.5)
    ax.set_xlim(left=0)
    ax.set_title(name,loc='left')
    ax.grid(axis='x',alpha=.18)
fig.supxlabel('Cumulative training and validation time (s)')
fig.suptitle('RSFM  ◆     SG-SNN  ●    Target unmet at epoch 8  △',fontsize=11)
save(fig,13)

sys.path.insert(0,str(A))
import figures
def ablation_save(fig,key):
    save(fig,{2:14,3:15,4:16}.get(int(key.split('_')[0])))
figures.save=ablation_save
figures.main()
s=pd.read_csv(OUT/'toys.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(9.5,3.35),layout='constrained')
for key,c,m,label in [('ELM',rust,'s','ELM'),('RanSNN',teal,'o','RSFM'),('linear',navy,'^','Linear')]:
    g=s[(s.task=='sync') & (s.method==key)]
    a.errorbar(g.level,g['mean'],yerr=g['std'],color=c,marker=m,capsize=3,label=label)
a.set_xticks(sorted(g.level.unique()))
a.set_xlabel('Coincidences in negative examples')
a.set_ylabel('Test accuracy (%)')
a.legend(frameon=False,fontsize=9,loc='lower center',ncol=3)
a.set_title('(a) Synchrony',loc='left')
g=s[s.task=='order'].set_index('method').loc[['RanSNN_fixed','reset_z','reset_all']]
b.bar(np.arange(3),g['mean'],yerr=g['std'],color=[teal,'#4677A0',rust],width=.58,capsize=4)
b.set_xticks(range(3),['Carry all','Clear trace','Clear all'])
b.set_ylabel('Test accuracy (%)')
b.set_title('(b) Temporal-order XOR',loc='left')
for ax in [a,b]:
    ax.set_ylim(0,106)
    ax.axhline(50,ls='--',color=navy,lw=.9)
    ax.grid(axis='y',alpha=.2)
save(fig,18)
assert all((figdir/f'Fig{i:02d}.pdf').stat().st_size>500 for i in range(2,20))
print('Created 18 numerical figures in generated/figures.')
