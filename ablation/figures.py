"""Publication figures from archived summaries. Axes in English for manuscript use."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent
figd=root/'figures';figd.mkdir(exist_ok=True)
ink='#19334b';muted='#557184';teal='#00796e';rust='#c34f28';blue='#35639d';gray='#dae3ea'
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans','font.size':10.4,
'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c6d1de',
'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,
'ytick.major.size':0,'axes.titleweight':'bold','axes.titlesize':12,'axes.titlepad':10,'axes.axisbelow':True})
def save(f,stem):
 for ext in ['pdf','png']:
  f.savefig(figd/(stem+'.'+ext),bbox_inches='tight',pad_inches=.09,dpi=220,facecolor='white')
 plt.close(f)
def rd(k):return pd.read_csv(root/(k+'.csv'))
def main():
 a=rd('compare_runs'); b=rd('runs').merge(rd('alignment')[['key','cka']])
 w=np.array(sorted(a.M.unique()))
 labs=[f'{m:,}\n{5120//m}' for m in w]
 u=a[a.schedule=='forced'].groupby('M').test_pct
 g=a[a.schedule=='grid'].groupby('M').test_pct
 f,(x,y)=plt.subplots(1,2,figsize=(10.35,3.8),gridspec_kw={'width_ratios':[2.45,1]})
 f.subplots_adjust(wspace=.23,top=.82,bottom=.18,left=.069,right=.98)
 for z in [x,y]:z.grid(axis='y',color='#e2eaf0')
 x.set_title('(a)  Fixed readout width, K ≥ 2',loc='left')
 x.set_xticks(range(6),labs[:6]);x.set_yticks([75,80,85,90,95]);x.set_ylim(73,97.3);x.set_ylabel('Test accuracy (%)')
 x.text(-.057,-.024,'M\nK',transform=x.transAxes,ha='right',va='top',weight='bold',fontsize=10)
 for h,color,mk,l,shift in [(u,teal,'o','First step included',-.047),(g,rust,'s','Interval endpoints',.047)]:
  x.errorbar(np.arange(6)+shift,h.mean().values[:6],yerr=h.std().fillna(0).values[:6],lw=1.7,marker=mk,capsize=3.5,ms=5,color=color,label=l)
 x.legend(frameon=False,loc='lower right',fontsize=9.5)
 y.set_title('(b)  M = 5,120, K = 1',loc='left')
 for i,sd in enumerate(sorted(a.seed.unique())):
  z=a[(a.seed==sd)&(a.M==5120)].sort_values('schedule')
  if len(z)==2:y.plot([0,1],z.test_pct.values,color='#a5b6c8',lw=1.3,zorder=1)
 y.set_xticks([0,1],['Step 1','Step 100']);y.set_xlim(-.48,1.48);y.set_yticks([50,60,70,80,90,100]);y.set_ylim(39,104)
 for j,(h,c,mk) in enumerate([(u,teal,'o'),(g,rust,'s')]):
  z=h.mean().values[-1]
  y.scatter(j,z,s=48,c=c,marker=mk,zorder=3)
  y.text(j,z+(3.5 if j else -6.8),f'{z:.2f}%',ha='center',va='center',weight='bold',color=c)
 save(f,'01_accuracy')
 f,(x,y)=plt.subplots(1,2,figsize=(10.3,3.25),gridspec_kw={'width_ratios':[1.14,1]})
 f.subplots_adjust(left=.067,right=.985,bottom=.2,top=.82,wspace=.24)
 hist=rd('first_hist').groupby('count_clipped_at_20').nimages.mean()/100
 x.set_title('(a)  Spikes per image at step 1, M = 5,120',loc='left')
 x.bar(np.arange(21),hist,width=.8,color=[rust]+[teal]*20)
 x.set_xticks([0,2,4,6,8,10,12,14,16,18,20],[0,2,4,6,8,10,12,14,16,18,'20+']);x.set_ylabel('Training images (%)')
 x.set_xlabel('Number of neurons firing');x.set_ylim(0,max(hist)*1.23)
 x.text(0,hist[0]+.55,f'{hist[0]:.1f}%',ha='center',color=rust,weight='bold')
 x.grid(axis='y',color='#e2eaf0')
 y.set_title('(b)  Nonconstant features by sample time',loc='left')
 taps=rd('tap_activity'); z=taps[taps.M==64].groupby('step').active_pct.mean()
 y.plot(z.index,z,color=teal,marker='o',ms=2.7)
 y.scatter(1,z.iloc[0],c=rust,s=36,zorder=4)
 y.annotate(f'Step 1: {z.iloc[0]:.1f}%',(1,z.iloc[0]),xytext=(13,-2),textcoords='offset points',color=rust)
 y.set_ylabel('Neurons varying across images (%)');y.set_xlabel('Sampled step, M = 64, K = 80')
 y.set_xlim(-2,101);y.set_ylim(0,107);y.set_yticks([0,25,50,75,100]);y.set_xticks([1,20,40,60,80,100]);y.grid(axis='y',color='#e2eaf0')
 save(f,'02_first_step')
 f,(x,y)=plt.subplots(1,2,figsize=(10.35,3.55))
 f.subplots_adjust(left=.068,right=.994,bottom=.17,top=.82,wspace=.26)
 x.set_title('(a)  Variance captured by leading modes',loc='left')
 x.set_xscale('log');x.set_xlim(1,5300);x.set_ylim(0,103);x.set_xlabel('Number of modes');x.set_ylabel('Cumulative share (%)');x.grid(axis='y',color='#e2eaf0')
 for m,s,c,l in [(64,'first',blue,'64 × 80'),(2560,'first',teal,'2,560 × 2'),(5120,'first',rust,'5,120 × 1, first'),(5120,'end','#713f89','5,120 × 1, last')]:
  curves=[]
  for key in b[(b.M==m)&(b.schedule==s)].key:
   ev=np.load(root/'results'/(key+'_lambda.npy'));curves.append(np.cumsum(ev)/ev.sum()*100)
  x.plot(np.arange(1,5121),np.mean(curves,0),lw=1.7,color=c,label=l)
 x.legend(frameon=False,fontsize=8.4,loc='upper left',handlelength=1.5)
 y.set_title('(b)  Feature alignment with digit labels',loc='left')
 for j,z in b.groupby(['M','schedule']):
  m,s=j; col=rust if (m==5120 and s=='first') else ('#713f89' if s=='end' else (blue if m==64 else teal))
  y.scatter(z.cka,z.test_pct,s=29,c=col,alpha=.83)
  if m in [64,5120,2560]:
   name={64:'64 × 80',2560:'2,560 × 2',5120:'Step 1' if s=='first' else 'Step 100'}[m]
   pos={64:(-56,2),2560:(-73,-9),5120:(24,2) if s=='first' else (-56,5)}[m]
   y.annotate(name,(z.cka.mean(),z.test_pct.mean()),textcoords='offset points',xytext=pos,fontsize=9,color=col)
 y.set_xlim(0,.46);y.set_ylim(43,103);y.set_yticks([50,60,70,80,90,100]);y.set_xlabel('Centered kernel alignment (training)');y.set_ylabel('Test accuracy (%)');y.grid(axis='y',color='#e2eaf0')
 save(f,'03_spectrum')
 f,(x,y)=plt.subplots(1,2,figsize=(10.35,3.6))
 f.subplots_adjust(left=.065,right=.987,bottom=.18,top=.82,wspace=.28)
 for z in [x,y]:z.grid(axis='y',color='#e2eaf0')
 q=b[b.schedule=='first'].groupby('M')
 x.set_title('(a)  End-to-end fit after input encoding',loc='left');x.set_ylabel('Elapsed time (s)')
 x.bar(range(7),q.feature_s.mean(),color=teal,label='Feature generation',width=.68)
 x.bar(range(7),q.readout_s.mean(),bottom=q.feature_s.mean(),color='#9bb3cc',label='Ridge readout',width=.68)
 x.errorbar(range(7),q.train_s.mean(),yerr=q.train_s.std().fillna(0),color=ink,fmt='none',capsize=3,lw=1.25)
 x.set_xticks(range(7),[str(m) for m in w],fontsize=9.5);x.set_xlabel('Neurons (M)');x.legend(loc='upper left',frameon=False,fontsize=9.5)
 y.set_title('(b)  Test accuracy versus fit time',loc='left')
 y.set_ylabel('Test accuracy (%)');y.set_xlabel('Elapsed time (s, log scale)');y.set_xscale('log')
 for (m,s),z in b.groupby(['M','schedule']):
  col=(rust if s=='end' else teal)
  xx=z.train_s.mean();yy=z.test_pct.mean()
  y.scatter(xx,yy,c=col,marker='s' if s=='end' else 'o',s=38)
  name=str(m) if m!=5120 else ('5120, last' if s=='end' else '5120, first')
  off=(5,-13) if m<2560 else ((-43,-13) if m==2560 else (-60,4))
  if m==256:off=(-26,3)
  if m==128:off=(2,-14)
  if m==2560:off=(-13,-18)
  if m==1024:off=(-26,6)
  if m==5120 and s=='end':off=(-48,5)
  y.annotate(name,(xx,yy),xytext=off,textcoords='offset points',color=col,fontsize=9.2)
 y.set_ylim(44,103);y.set_yticks([50,60,70,80,90,100]);y.set_xlim(b.train_s.min()*.82,b.train_s.max()*1.2)
 ticks=[v for v in [1,2,3,5,10,20,30,50] if y.get_xlim()[0]<=v<=y.get_xlim()[1]]
 y.set_xticks(ticks,[str(v) for v in ticks]);y.minorticks_off()
 save(f,'04_cost')
if __name__=='__main__':main()
