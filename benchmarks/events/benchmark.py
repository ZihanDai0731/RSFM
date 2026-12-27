"""Paired RSFM versus SG-SNN. Start in this directory. All times are seconds."""
from pathlib import Path
from time import perf_counter as tick
import numpy as np, pandas as pd, torch, math, json, sys, platform, hashlib, datetime
from torch import nn
import torch.nn.functional as F
BASE=Path(__file__).resolve().parent
DEVICE=torch.device('cpu')
C=dict(M=512,dt=1.,w_std=.3,tau_syn=[2.,10.],tau_mem=[10.,30.],threshold=[.5,1.5],refractory_steps=1,
       filter_alpha=.9,ridge_alpha=1.,ridge_dtype='float32',sg_lr=.003,sg_beta=5.,epochs=8,seeds=[11,22,33],
       taps=[1,6,9,12,15,18,21,24,27,30],steps=30,threads=4)
def generator(seed):
    return torch.Generator(device=DEVICE).manual_seed(int(seed))
class HardSpike(torch.autograd.Function):  # 自定义硬阈值前向与光滑替代反向。
    @staticmethod  # forward 不依赖类的实例。
    def forward(ctx, gap, beta):  # gap 为膜电位减阈值，beta 为反向陡度。
        ctx.save_for_backward(gap)  # 保存反向计算所需的阈值距离。
        ctx.beta = beta  # 陡度是固定超参数，不求梯度。
        return (gap >= 0).to(gap.dtype)  # 前向仍严格输出 0 或 1。

    @staticmethod  # backward 同样使用静态接口。
    def backward(ctx, grad_output):  # grad_output 为上游传来的梯度。
        (gap,) = ctx.saved_tensors  # 取回前向的阈值距离。
        slope = (1 + ctx.beta * gap.abs()).reciprocal().square()  # 计算快 sigmoid 形式的替代导数。
        return grad_output * slope, None  # 只向 gap 回传梯度。

class LIFHidden(nn.Module):  # 同一个类实现冻结随机 SNN 与可训练 SG-SNN。
    def __init__(self, seed, trainable):  # 两种 SNN 用同一 seed 生成完全相同的初值。
        super().__init__()  # 初始化 PyTorch 模块。
        rng = generator(seed)  # 此随机流只用于隐藏参数。
        m = C["M"]  # 隐藏神经元个数。
        w = torch.randn((m, N_CHANNELS), device=DEVICE, generator=rng) * C["w_std"]  # 独立零均值高斯，无隐藏偏置。
        self.weight = nn.Parameter(w, requires_grad=trainable)  # RSFM 冻结；SG-SNN 训练。
        for name, bounds in (("tau_syn", C["tau_syn"]), ("tau_mem", C["tau_mem"]), ("threshold", C["threshold"])):  # 逐类独立采样参数。
            u = torch.rand(m, device=DEVICE, generator=rng)  # 每个神经元生成一个独立均匀数。
            self.register_buffer(name, bounds[0] + (bounds[1] - bounds[0]) * u)  # 固定参数随模块移动，不由优化器更新。

    def forward(self, spikes, reset_every=0):  # 输入为 (时间, 批次, 输入维度)，默认跨箱保留状态。
        drive = F.linear(spikes.to(self.weight.dtype), self.weight)  # 一次批量矩阵乘法计算所有时刻的 W s_t。
        current = drive.new_zeros(drive.shape[1:])  # 每个样本和神经元的初始电流清零。
        voltage = torch.zeros_like(current)  # 初始复位后膜电位为零。
        filtered = torch.zeros_like(current)  # 初始滤波状态为零。
        refractory = torch.zeros_like(current, dtype=torch.long)  # 初始不应期计数为零。
        syn_decay = 1 - C["dt"] / self.tau_syn  # Euler 突触衰减因子。
        mem_step = C["dt"] / self.tau_mem  # Euler 膜电位增量系数。
        use_sg = torch.is_grad_enabled() and self.weight.requires_grad  # 只有 SG 训练时才需要替代反向。
        samples = []  # 仅保存采样时刻的滤波状态。
        for t, drive_t in enumerate(drive.unbind(0), start=1):  # t 从真实第 1 步开始。
            if reset_every and t > 1 and (t - 1) % reset_every == 0:  # 新窗口的首箱之前清状态。
                current = torch.zeros_like(current)  # 清突触电流。
                voltage = torch.zeros_like(voltage)  # 清膜电位。
                filtered = torch.zeros_like(filtered)  # 清滤波记忆。
                refractory = torch.zeros_like(refractory)  # 清剩余不应期。
            current = syn_decay * current + drive_t  # 电流持续更新，不受不应期影响。
            active = refractory.eq(0)  # 先用递减前的计数判断是否允许膜电位更新。
            refractory = (refractory - 1).clamp_min(0)  # 再减少剩余不应期步数。
            candidate = voltage + (-voltage + current) * mem_step * active  # 掩码只关闭膜电位增量。
            gap = candidate - self.threshold  # 计算距发放阈值的差。
            spike = HardSpike.apply(gap, C["sg_beta"]) if use_sg else gap.ge(0).to(candidate.dtype)  # 两种模式前向均为硬阈值。
            spike = spike * active  # 不应期内不发放。
            fired = spike.detach().bool()  # 复位与不应期不对离散触发事件求导。
            voltage = torch.where(fired, 0.0, candidate)  # 只将发放神经元的膜电位硬复位到零。
            refractory = torch.where(fired, C["refractory_steps"], refractory)  # 为新发放者装入不应期。
            filtered = C["filter_alpha"] * filtered + spike  # 脉冲立即计入本步滤波值。
            if t in C["taps"]:  # 仅在指定真实步采样，包括 t=1。
                samples.append(filtered)  # 更新不是原地操作，已保存的张量不会被改写。
        return torch.cat(samples, dim=1)  # 时间优先拼接，形状 (B,MK)。

def fit_ridge(H, labels, alpha):  # H 是训练特征缓存，允许本函数就地复用以节省内存。
    dtype = getattr(torch, C["ridge_dtype"])  # 读取岭求解精度，使用配置指定的精度。
    X = H.to(dtype=dtype)  # 必要时转成双精度；原矩阵随后释放。
    n, d = X.shape  # 分别为样本数和读出维数。
    std, mean = torch.std_mean(X, dim=0, correction=0)  # 只用训练特征计算总体标准差和均值。
    scale = torch.where(std > 0, std, 1.0) * math.sqrt(d)  # 保留零方差列并应用全局特征缩放。
    X.sub_(mean).div_(scale)  # 就地标准化成读出的训练坐标。
    xbar = X.mean(0)  # 记录有限精度下可能残留的均值。
    X.sub_(xbar)  # 进一步中心化，截距可解析恢复。
    Y = F.one_hot(labels, num_classes=N_CLASSES).to(dtype).mul_(2).sub_(1)  # 把类别转成每类一列的 ±1 目标。
    ybar = Y.mean(0)  # 保存目标均值。
    Y.sub_(ybar)  # 消去未惩罚的截距。
    if d <= n:  # 特征更少时，解 d×d 原问题。
        gram = X.T @ X  # 计算标准化特征的列 Gram。
        gram.diagonal().add_(alpha)  # 仅对线性权重施加岭正则。
        coef = torch.cholesky_solve(X.T @ Y, torch.linalg.cholesky(gram))  # 用 Cholesky 求解而不显式求逆。
    else:  # 样本更少时，解 n×n 对偶问题。
        gram = X @ X.T  # 计算标准化特征的行 Gram。
        gram.diagonal().add_(alpha)  # 对偶线性系统的对角正则。
        coef = X.T @ torch.cholesky_solve(Y, torch.linalg.cholesky(gram))  # 转回特征空间的读出系数。
    raw_coef = coef / scale[:, None]  # 把逐列标准化折叠进原始特征系数。
    raw_bias = ybar - xbar @ coef - mean @ raw_coef  # 把中心化贡献吸收到未惩罚截距。
    return raw_coef.to(H.dtype), raw_bias.to(H.dtype)  # 推理回到共同的模型精度。

def assemble(seed,sg):
    net=LIFHidden(seed,sg)
    if not sg:return net
    head=nn.Linear(D,N_CLASSES)
    nn.init.uniform_(head.weight,-1/math.sqrt(D),1/math.sqrt(D),generator=generator(seed+200000))
    nn.init.zeros_(head.bias)
    opt=torch.optim.Adam([*net.parameters(),*head.parameters()],lr=C['sg_lr'])
    return net,head,opt

def batches(split):
    return range(0,len(Y[split]),batch)
def data(split,i):
    return X[split][i:i+batch].transpose(0,1).contiguous(),Y[split][i:i+batch]
def update(net,head,opt,x,y):
    opt.zero_grad(set_to_none=True)
    logits=head(net(x)/math.sqrt(D))
    loss=F.cross_entropy(logits,y)
    loss.backward()
    opt.step()
    return loss.detach()*len(y)
@torch.no_grad()
def evaluate(predict,split):
    out=torch.cat([predict(data(split,i)[0]) for i in batches(split)])
    assert torch.isfinite(out).all()
    pred=out.argmax(1)
    return int(pred.eq(Y[split]).sum()),pred.numpy()
@torch.no_grad()
def solve(net,n):
    h=torch.empty((n,D))
    for i in range(0,n,batch):
        x,y=data('train',i)
        h[i:i+len(y)]=net(x)
    w,b=fit_ridge(h,Y['train'][:n],C['ridge_alpha'])
    return lambda x:net(x)@w+b
def warmup(seed):
    # 确认两种初始化与共同前向相同。用临时模型预热，计时后重新初始化。
    frozen=assemble(seed,False)
    net,head,opt=assemble(seed,True)
    x,y=data('train',0)
    assert all(torch.equal(a,b) for a,b in zip(frozen.state_dict().values(),net.state_dict().values()))
    assert torch.equal(net(x).detach(),frozen(x))
    update(net,head,opt,x,y)
    assert not torch.equal(frozen.weight,net.weight)
    assert torch.isfinite(solve(frozen,len(y))(x)).all()
def run_task(name,out):
    global X,Y,D,N_CHANNELS,N_CLASSES,batch
    torch.set_num_threads(C['threads'])
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(2026)
    batch=8 if name=='POKER' else 64
    out=Path(out)/name;out.mkdir(exist_ok=False,parents=True)
    cache=BASE/'cache'/(name+'.npz')
    with np.load(cache) as f:
        a,labels,split,N_CHANNELS=f['a'],f['y'],f['split'],int(f['dim'])
    data_ids=pd.read_csv(cache.with_suffix('.csv'))
    assert np.array_equal(data_ids.label,labels) and np.array_equal(data_ids.split,split)
    N_CLASSES=int(labels.max()+1);D=C['M']*len(C['taps'])
    assert C['steps']==a.shape[1] and min(C['taps'])==1 and max(C['taps'])<=a.shape[1]
    X={k:torch.from_numpy(np.unpackbits(a[split==k],axis=2,count=N_CHANNELS)) for k in ['train','val','test']}
    Y={k:torch.from_numpy(labels[split==k]).long() for k in X}
    assert all(len(torch.unique(v))==N_CLASSES for v in Y.values())
    n,nv,nt=[len(v) for v in Y.values()]
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu=next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in l),cpu)
    cfg=dict(**C,dataset=name,batch=batch,dim=N_CHANNELS,classes=N_CLASSES,D=D,n_train=n,n_val=nv,n_test=nt,
        input_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),torch=torch.__version__,numpy=np.__version__,
        cpu=cpu,device=str(DEVICE),python=platform.python_version(),nparams=C['M']*N_CHANNELS+(D+1)*N_CLASSES,
        train_first_unique=int(len(np.unique(a[split=='train',0],axis=0))),train_first_empty=int((~a[split=='train',0].any(1)).sum()))
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    print(name,cfg,flush=True)
    rows=[];track=[];preds=[];pairs=[]
    for idx,seed in enumerate(C['seeds']):
        warmup(seed)
        order=['RSFM','SG-SNN'] if idx%2==0 else ['SG-SNN','RSFM']
        for method in order:
            def record(e,train,vt,correct,loss=None):
                track.append(dict(dataset=name,seed=seed,method=method,epoch=e,train_s=train,val_s=vt,
                    total_s=train+vt,val_correct=correct,val_pct=100*correct/nv,loss=loss))
                print(name,seed,method,e,round(train,3),correct,nv,flush=True)
            if method=='RSFM':
                t=tick()
                frozen=assemble(seed,False)
                predict=solve(frozen,n)
                train=tick()-t
                t=tick()
                best,_=evaluate(predict,'val')
                vt=tick()-t
                at=1;record(1,train,vt,best)
            else:
                t=tick()
                net,head,opt=assemble(seed,True)
                rng=np.random.default_rng(seed+300000)
                train=tick()-t;vt=0;best=-1
                def predict(x):return head(net(x)/math.sqrt(D))
                for e in range(1,C['epochs']+1):
                    t=tick();loss=torch.zeros(())
                    for i in rng.permutation(list(batches('train'))):
                        loss+=update(net,head,opt,*data('train',int(i)))
                    train+=tick()-t
                    t=tick();v,_=evaluate(predict,'val')
                    vt+=tick()-t
                    if v>best:
                        best,at=v,e
                        chosen=[a.detach().clone() for a in [net.weight,head.weight,head.bias]]
                    record(e,train,vt,v,loss.item()/n)
                final_correct,final_p=evaluate(predict,'test')  # 固定末轮的敏感性分析，仅记录，绝不选参。
                with torch.no_grad():
                    for param,value in zip([net.weight,head.weight,head.bias],chosen):param.copy_(value)
            correct,p=evaluate(predict,'test')
            if method=='RSFM':final_correct,final_p=correct,p
            rows.append(dict(dataset=name,last_test_correct=final_correct,last_test_pct=100*final_correct/nt,seed=seed,method=method,train_s=train,best_epoch=at,
                  best_val_correct=best,val_pct=100*best/nv,test_correct=correct,n_test=nt,test_pct=100*correct/nt))
            print('TEST',name,seed,method,correct,nt,flush=True)
            preds.append(pd.DataFrame(dict(dataset=name,seed=seed,method=method,id=data_ids.loc[split=='test','id'].values,
                                           label=Y['test'].numpy(),prediction=p,last_prediction=final_p)))
            pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
            pd.DataFrame(track).to_csv(out/'checkpoints.csv',index=False)
            pd.concat(preds).to_csv(out/'predictions.csv',index=False)
        rs=next(r for r in track if r['method']=='RSFM' and r['seed']==seed)
        sg=[r for r in track if r['method']=='SG-SNN' and r['seed']==seed]
        hit=next((r for r in sg if r['val_correct']>=rs['val_correct']),None)
        pairs.append(dict(dataset=name,seed=seed,rs_target=rs['val_correct'],n_val=nv,rs_total_s=rs['total_s'],
            sg_match_epoch=hit['epoch'] if hit else None,sg_match_s=hit['total_s'] if hit else None,
            matched_ratio=hit['total_s']/rs['total_s'] if hit else None,sg_budget_s=sg[-1]['total_s'],
            budget_ratio=sg[-1]['train_s']/rs['train_s']))
        pd.DataFrame(pairs).to_csv(out/'pairs.csv',index=False)
    s=pd.DataFrame(rows).groupby(['dataset','method']).agg(test_pct=('test_pct','mean'),test_sd=('test_pct','std'),
        train_s=('train_s','mean'),train_sd=('train_s','std'),val_pct=('val_pct','mean')).reset_index()
    print(s.to_string(index=False),flush=True)
    s.to_csv(out/'summary.csv',index=False)
if __name__=='__main__':
    folder=BASE/'runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    print(folder,flush=True)
    for task in sys.argv[1:] or ['POKER','Gesture','NMNIST']:run_task(task,folder)
