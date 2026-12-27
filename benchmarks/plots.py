"""Publish all charts in editable SVG, vector PDF and 300 dpi PNG."""
from audit import BASE,OUT,METHODS,NAMES,SEEDS,compute
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
C=['#00786e','#bd4b23']; ink='#192f49'; muted='#51677e'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.7,'axes.spines.top':False,
   'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#afbfca',
   'axes.titleweight':'bold','axes.titlesize':12,'text.color':ink,'axes.labelcolor':ink,
   'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0,
   'pdf.fonttype':42,'svg.fonttype':'none','axes.titlepad':9,'axes.axisbelow':True})
def save(f,n):
    for ext in ['png','pdf','svg']:
        d=OUT/ext;d.mkdir(exist_ok=True)
        f.savefig(d/(n+'.'+ext),dpi=300,facecolor='white',bbox_inches='tight',pad_inches=.10)
    plt.close(f)
def legend(f,top=1,ring=False):
    h=[Line2D([],[],marker=m,color=c,ls='none',ms=8,label=s) for m,c,s in zip(['D','o'],C,METHODS)]
    if ring:h.append(Line2D([],[],marker='o',mfc='none',mec=ink,ms=10,ls='none',label='First SG match'))
    f.legend(handles=h,loc='upper center',bbox_to_anchor=(.53,top),ncol=len(h),frameon=False,handletextpad=.25)
def overview(a):
    s=a['overview'];f,(x,y)=plt.subplots(1,2,figsize=(10.5,3.95),gridspec_kw={'wspace':.2})
    f.subplots_adjust(top=.75,bottom=.17,left=.14,right=.98)
    for axis,fields,title in [(x,['rs_test','sg_test'],'Test accuracy (%)'),(y,['rs_s','sg_s'],'Training time (s)  ·  log scale')]:
        axis.set_title(title,loc='left')
        axis.grid(axis='x',color='#e2eaf0')
        axis.set_ylim(3.5,-.5)
        axis.set_yticks(range(4),s.dataset if axis==x else ['']*4)
        axis.spines['bottom'].set_visible(False)
        for i,row in s.iterrows():
            if i%2==0:axis.axhspan(i-.49,i+.49,color='#f4f7f9',zorder=-2)
            for j,k in enumerate(fields):
                b=i-.16+.32*j
                v=row[k]
                axis.scatter(v,b,color=C[j],marker=['D','o'][j],s=42,zorder=4)
                label=f'{v:.3f}' if v<.1 else f'{v:.2f}'
                axis.annotate(label,(v,b),xytext=(8,0),textcoords='offset points',va='center',color=C[j],weight='bold',fontsize=10)
    x.set_xlim(57,110);x.set_xticks([60,70,80,90,100])
    y.set_xscale('log');y.set_xlim(.026,800);y.set_xticks([.1,1,10,100],['0.1','1','10','100']);y.minorticks_off()
    legend(f)
    save(f,'01_overview')
def curves(a):
    for i,(key,name) in enumerate(NAMES.items()):
        sub=a['checkpoints'].query('dataset==@name')
        f,ax=plt.subplots(1,3,figsize=(10.5,3.62),sharey=True)
        f.subplots_adjust(top=.72,bottom=.21,wspace=.13)
        legend(f,1.02,True)
        for seed,x in zip(SEEDS,ax):
            g=sub[sub.seed==seed];z=g[g.method=='RSFM'].iloc[0];b=g[g.method=='SG-SNN']
            h=b[b.val_correct>=z.val_correct]
            x.axhline(z.val_pct,ls=(0,(4,3)),lw=1.3,color=C[0],alpha=.8)
            x.scatter(z.total_s,z.val_pct,marker='D',s=48,color=C[0],zorder=5)
            x.plot(b.total_s,b.val_pct,'o-',ms=5,lw=1.8,color=C[1])
            if len(h):
                x.scatter(h.iloc[0].total_s,h.iloc[0].val_pct,s=145,edgecolor=ink,facecolor='none',lw=1.35,zorder=6)
            x.set_title('Seed '+str(seed),fontsize=11)
            x.set_xlim(0,b.total_s.max()*1.075)
            x.set_ylim([(89.6,96.6),(86.5,95.5),(37,69),(44,108)][i])
            x.grid(axis='y',color='#dee6ec')
            x.xaxis.set_major_locator(MaxNLocator(nbins=4))
            x.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if key=='POKER':x.set_yticks([50,62.5,75,87.5,100])
        ax[0].set_ylabel('Validation accuracy (%)')
        f.text(.515,.024,'Cumulative training and validation time (s)',ha='center')
        f.text(.017,.95,name,fontsize=12,weight='bold',va='center')
        save(f,f'{i+2:02}_{key}_validation')
def errors(a):
    for n,(key,name) in enumerate(list(NAMES.items())[1:]):
        poker=key=='POKER'
        f,axs=plt.subplots(1,2,figsize=(10.2,4.7 if not poker else 3.05))
        f.subplots_adjust(wspace=.18,left=.07,right=.99,bottom=.14,top=.86)
        for j,(x,m) in enumerate(zip(axs,METHODS)):
            mat=pd.read_csv(OUT/f'{key}_{m}_counts.csv',index_col=0).to_numpy()
            labels=['Club','Heart','Diamond','Spade'] if poker else [str(i) for i in range(len(mat))]
            cm=LinearSegmentedColormap.from_list('matrix',['#f4f7fa',C[j]])
            x.imshow(mat/mat.sum(1,keepdims=True),cmap=cm,vmin=0,vmax=1,aspect='auto')
            x.set_xticks(range(len(mat)),labels);x.set_yticks(range(len(mat)),labels)
            x.set_title(name+'   /   '+m,color=C[j]);x.set_xlabel('Predicted class',labelpad=6)
            if j==0:x.set_ylabel('True class')
            for spine in x.spines.values():spine.set_visible(False)
            for (r,c),v in np.ndenumerate(mat):
                if v:x.text(c,r,str(v),ha='center',va='center',fontsize=10 if not poker else 12,
                        color='white' if v/mat[r].sum()>.62 else ink,weight='bold' if r==c else 'normal')
        save(f,f'{n+6:02}_{key}_confusion')
    f,axs=plt.subplots(1,2,figsize=(10.35,3.65),gridspec_kw={'width_ratios':[1.7,1]})
    f.subplots_adjust(top=.77,wspace=.22);legend(f,1.04)
    for j,x in enumerate(axs):
        g=a['gesture_users'] if j else a['recall'].query("dataset=='Gesture' or dataset=='DVS Gesture'")
        for k,m in enumerate(METHODS):
            b=g[g.method==m]
            x.plot((b.user if j else b.label)+.15*(k-.5),b.accuracy if j else b.recall_pct,
                    marker=['D','o'][k],color=C[k],ls='none',ms=7)
        x.set_xticks(b.user if j else b.label)
        x.set_title(['DVS Gesture   /   Recall by class','Accuracy by participant'][j],loc='left')
        x.grid(axis='y',color='#dee6ec');x.set_ylim(0,104)
        x.set_ylabel('%');x.set_xlabel(['Class ID','Participant ID'][j])
    save(f,'09_Gesture_breakdown')
    f,x=plt.subplots(figsize=(9.2,2.5));k=np.arange(3)
    b=a['runs'].query("dataset=='POKER-DVS' and method=='SG-SNN'")
    for j,(v,t,c) in enumerate([(b.test_pct,'SG selected',C[1]),(b.epoch8_test_pct,'SG epoch 8','#536b91'),([100]*3,'RSFM',C[0])]):
        r=x.bar(k+(j-1)*.23,v,width=.20,label=t,color=c)
        x.bar_label(r,fmt='%.0f%%',padding=2,fontsize=10,color=c)
    x.set_xticks(k,[f'Seed {s}  /  selected epoch {e}' for s,e in zip(SEEDS,b.selected_epoch)])
    x.set_ylim(0,120);x.set_yticks([0,50,100]);x.grid(axis='y',color='#dee6ec')
    x.set_ylabel('Test accuracy (%)')
    x.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.61,1.28))
    x.set_title('POKER-DVS',loc='left',y=1.095)
    save(f,'10_POKER_selection')
def budget(a):
    f,axs=plt.subplots(1,4,figsize=(11.2,3.34))
    f.subplots_adjust(wspace=.28,top=.72,bottom=.21)
    for x,name in zip(axs,NAMES.values()):
        g=a['checkpoints'].query("dataset==@name and method=='SG-SNN'")
        for seed,c,m in zip(SEEDS,['#5678a7','#bc562b','#008276'],['o','s','^']):
            z=g[g.seed==seed]
            x.plot(z.epoch,z.loss,marker=m,ms=4,color=c,label='Seed '+str(seed))
        x.set_title(name,fontsize=11);x.set_xticks([1,2,4,6,8]);x.grid(axis='y',color='#dee6ec')
        x.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axs[0].set_ylabel('Training loss')
    f.text(.515,.027,'SG-SNN epoch',ha='center')
    f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
    save(f,'11_SG_training_loss')
    r=pd.read_csv(BASE/'mnist/runs.csv')
    f,axs=plt.subplots(1,2,figsize=(9,2.35))
    f.subplots_adjust(wspace=.25)
    for x,k,title in zip(axs,['train_s','cuda_peak_mib'],['MNIST   /   Training (s)','Peak GPU allocation (GiB)']):
        vals=[r[r.method==m][k].mean()/(1024 if k=='cuda_peak_mib' else 1) for m in ['RanSNN','SG-SNN']]
        z=x.barh([1,0],vals,height=.44,color=C)
        x.set_yticks([1,0],METHODS);x.set_xlim(0,max(vals)*1.31);x.set_ylim(-.5,1.5)
        x.bar_label(z,fmt='%.2f',padding=4);x.set_title(title,loc='left')
        x.grid(axis='x',color='#dee6ec')
    save(f,'12_MNIST_resources')
def draw(a):
    overview(a);curves(a);errors(a);budget(a)
if __name__=='__main__':draw(compute())
