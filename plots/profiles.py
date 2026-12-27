from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
base=Path(__file__).resolve().parents[1]
root=base/'benchmarks/profiles'
x=pd.read_csv(root/'windows.csv'); y=pd.read_csv(root/'occupancy.csv')
plt.rcParams.update({'pdf.fonttype':42,'font.size':10.5,'font.family':'DejaVu Sans','text.color':'#1c3246','axes.labelcolor':'#1c3246'})
fig,ax=plt.subplots(3,4,figsize=(9.7,4.65),gridspec_kw={'width_ratios':[1,1,1,2.25]})
fig.subplots_adjust(wspace=.24,hspace=.18,left=.16,right=.99,top=.91,bottom=.10)
cmap=LinearSegmentedColormap.from_list('occ',['#f4f7fa','#7bbfb5','#006c66','#112c46'])
for i,(k,label) in enumerate([('NMNIST','N-MNIST\nDigit 8'),('Gesture','DVS Gesture\nClapping'),('POKER','POKER-DVS\nHeart')]):
 b=x[x.task==k]
 mats=[np.array([list(map(int,q.split(','))) for q in b[b.window==j].counts]) for j in (1,2,3)]
 ax[i,0].text(-.20,.5,label,ha='right',va='center',transform=ax[i,0].transAxes,linespacing=1.45,weight='bold')
 for j,z in enumerate(mats):
  p=ax[i,j]
  p.imshow(z,vmin=0,vmax=np.max(mats),cmap=cmap,interpolation='nearest');p.axis('off')
  if not i:p.set_title(['Bins 1–10','Bins 11–20','Bins 21–30'][j],fontsize=11,pad=7)
 p=ax[i,3];g=y[y.task==k]
 p.plot(g.step,g.occupied_pct,lw=1.6,color='#006c66',marker='o',ms=2.4)
 p.fill_between(g.step,0,g.occupied_pct,color='#e1f2ef')
 p.set_ylim(0,[14,28,5.5][i]);p.set_yticks([[0,6,12],[0,12,24],[0,2,4]][i])
 p.set_xlim(1,30);p.set_xticks([1,5,10,15,20,25,30])
 p.spines[['left','right','top']].set_visible(False);p.spines['bottom'].set_color('#b6c7cf')
 p.tick_params(length=0,labelsize=9);p.grid(axis='y',color='#d4dfe6',lw=.55)
 if i==0:p.set_title('Active input channels (%)',fontsize=11,pad=7)
 if i==2:p.set_xlabel('Time bin')
 else:p.set_xticklabels([])
fig.savefig(base/'generated/figures/Fig03.pdf',bbox_inches='tight',pad_inches=.07)
