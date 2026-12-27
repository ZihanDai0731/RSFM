"""Score distributions on static and temporal-order XOR."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
r=Path(__file__).resolve().parents[1]/'generated'
def data(n):
    return pd.read_csv(r/(n+'.csv'))
o=data('order_margins')
ink='#19334b';teal='#00796e';rust='#c34f28';gray='#dfe8ee';blue='#35639d'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c6d1de','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold','axes.titlesize':11,'axes.titlepad':9,'axes.axisbelow':True})
def save(f,k):
 f.savefig(r/'figures'/('Fig17.pdf' if k=='static' else 'Fig19.pdf'),bbox_inches='tight',pad_inches=.07)
 plt.close(f)
df=data('static_predictions');df=df[df['repeat']==0]
f,axs=plt.subplots(1,3,figsize=(10.3,3.36))
f.subplots_adjust(wspace=.35,bottom=.27,top=.86)
for j,(ax,key,title) in enumerate(zip(axs,['linear','ELM','RanSNN'],['Raw coordinates','ReLU ELM','RSFM'])):
 p=df[key+'_margin'].values
 assert np.array_equal(p>1e-12,df[key])
 for cls,col in [(1,teal),(0,rust)]:
  z=df[df.y==cls]
  if j==0:
   ax.scatter(z.x1,z.x2,color=col,s=2,alpha=.6,rasterized=False)
   ax.set(xlim=(0,1),ylim=(0,1),xlabel='Input 1',ylabel='Input 2')
   ax.set_xticks([0,.2,.5,.8,1]);ax.set_yticks([0,.2,.5,.8,1])
  else:
   ax.hist(z[key+'_margin'],bins=np.linspace(-max(abs(p))*1.05,max(abs(p))*1.05,49),color=col,alpha=.86)
   ax.set(xlabel='Class 1 score − class 0 score',ylabel='Examples')
   ax.axvline(0,color=ink,lw=.9,ls='--')
 ax.set_title('('+chr(97+j)+')  '+title,loc='left')
f.legend(handles=[Line2D([],[],marker='o',color=c,ls='none',label=k,ms=6) for k,c in [('Class 0',rust),('Class 1',teal)]],loc='lower center',frameon=False,ncol=2,bbox_to_anchor=(.51,.001))
save(f,'static')
f,axs=plt.subplots(1,3,figsize=(10.3,3.08),sharey=True)
f.subplots_adjust(wspace=.22,bottom=.22,top=.85,left=.084,right=.99)
for j,(ax,m,name) in enumerate(zip(axs,['RanSNN_fixed','reset_z','reset_all'],['Carry all states','Clear only z','Clear all states'])):
 z=o[o.model==m]
 ax.axhline(0,c=ink,ls='--',lw=1)
 for i,label in enumerate(['AB_AB','BA_BA','AB_BA','BA_AB']):
  vals=z[label].to_numpy()
  co=teal if i<2 else rust
  l,a1,v,a3,h=np.percentile(vals,[5,25,50,75,95])
  ax.plot([i,i],[l,h],color=co,lw=1.4)
  ax.plot([i,i],[a1,a3],lw=9,color=co,solid_capstyle='butt')
  ax.scatter(i,v,color=ink,s=32,edgecolors='white',linewidths=.75,zorder=5)
 ax.set_xticks(range(4),['AB\nAB','BA\nBA','AB\nBA','BA\nAB'])
 ax.set_xlim(-.55,3.55);ax.set_title('('+chr(97+j)+')  '+name,loc='left');ax.grid(axis='y',color=gray)
 if not j:ax.set_ylabel('Class 1 score − class 0 score')
save(f,'order')
