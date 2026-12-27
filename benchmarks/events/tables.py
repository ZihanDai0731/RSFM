"""Export numbers and per-seed comparisons for the bilingual XeLaTeX project."""
from pathlib import Path
import pandas as pd, numpy as np
from analyze import TASKS,titles,ROOT
def make(dest=ROOT/'summary'):
    dest=Path(dest)
    s=pd.read_csv(dest/'comparison.csv').set_index(['dataset','method'])
    p=pd.read_csv(dest/'matched.csv')
    r=pd.read_csv(dest/'per_seed.csv')
    tab=r'''\begin{table}[htbp]\centering\small
\caption{\ifrsfmzh 事件实验中的测试准确率（\%）与训练时间（秒）。报告三个种子的均值与样本标准差。SG 的主结果按验证集选轮，末列为固定第 8 轮的平均测试准确率。训练时间包含 SG 全部 8 轮，均不含验证。\else Event benchmarks. Test accuracy (\%) and training time (seconds) are means $\pm$ sample standard deviations over three seeds. SG selection uses validation accuracy. The last column gives mean test accuracy at epoch 8. Time covers the full training budget and excludes validation.\fi}\label{tab:events}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lrrrrr@{}}\toprule
&\multicolumn{2}{c}{\ifrsfmzh 测试准确率\else Test accuracy\fi}&\multicolumn{2}{c}{\ifrsfmzh 训练时间\else Training time\fi}&\ifrsfmzh 末轮\else Last epoch\fi\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
\ifrsfmzh 数据集\else Dataset\fi & RSFM & SG-SNN & RSFM & SG-SNN & SG-SNN\\\midrule
'''
    def pm(row,kind,sd,n=2):return f'${row[kind]:.{n}f}\\pm{row[sd]:.{n}f}$'
    for d,label in zip(TASKS,titles):
        a,b=[s.loc[(d,m)] for m in ['RSFM','SG-SNN']]
        tab+=' & '.join([label,pm(a,'test_mean','test_sd'),pm(b,'test_mean','test_sd'),pm(a,'train_mean_s','train_sd_s',3 if d=='POKER' else 2),pm(b,'train_mean_s','train_sd_s'),f'{b.last_pct:.2f}'])+r'\\'+'\n'
    tab+=r'''\bottomrule\end{tabular}\end{table}'''
    (dest/'event_table.tex').write_text(tab,encoding='utf8')
    pairs=r'''\begin{table}[htbp]\centering\small
\caption{\ifrsfmzh 逐种子验证配对。目标是 RSFM 验证正确数。两列时间均含验证，单位为秒。横线表示 8 轮内未追平。选中轮为验证准确率首次达到全程最高值的轮次。\else Per-seed validation matches. Targets are RSFM validation counts. Times in seconds include validation. A dash denotes no observed match in eight epochs. The selected epoch is the earliest validation maximum.\fi}\label{tab:eventpairs}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrrrrr@{}}\toprule
\ifrsfmzh 数据集\else Dataset\fi & \ifrsfmzh 种子\else Seed\fi & \ifrsfmzh 目标\else Target\fi & \ifrsfmzh RSFM 时间\else RSFM (s)\fi & \ifrsfmzh SG 追平轮\else Match epoch\fi & \ifrsfmzh SG 追平时间\else SG (s)\fi & \ifrsfmzh 选中轮\else Selected\fi\\\midrule
'''
    for i,(d,label) in enumerate(zip(TASKS,titles)):
        if i:pairs+=r'\midrule'+'\n'
        for j,x in enumerate(p[p.dataset==d].itertuples()):
            y=r[(r.dataset==d)&(r.seed==x.seed)&(r.method=='SG-SNN')].iloc[0]
            hit=pd.notna(x.sg_first_epoch)
            pairs+=' & '.join([label if j==0 else '',str(x.seed),f'{x.target}/{x.n_val}',f'{x.rs_total_s:.3f}',str(int(x.sg_first_epoch)) if hit else '---',f'{x.sg_first_s:.3f}' if hit else '---',str(int(y.best_epoch))])+r'\\'+'\n'
    pairs+=r'''\bottomrule\end{tabular}\end{table}'''
    (dest/'event_pairs.tex').write_text(pairs,encoding='utf8')
if __name__=='__main__':make()
