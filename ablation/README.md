# RSFM 在 MNIST 上的固定维度实验

解压后从本目录打开 MNIST_MK5120.ipynb。前半部分直接读取归档的实测结果，几秒钟即可浏览。后半部分可在新目录中单独重跑，保持归档文件不变。

## 实验与文件

- 主实验使用 64、128、256、512、1024、2560、5120 个神经元，采样数为 5120 / M。仿真 100 步，首步必采，其余采样点为 floor(100*j/K)，j 从 2 到 K。
- 对照组使用 floor(100*j/K)，j 从 1 到 K。M=64 时第一点仍是 1，复用主实验。每个种子有 13 个不同配置，共 39 次拟合。每种规则汇总 7 行，逐种子表中两种规则共有 42 行。K=1 的两组均完整仿真 100 步后再计时结束。
- comparison.csv 汇总两套规则的验证和测试准确率。compare_runs.csv 列出各个种子的采样点。forced 表示首步必采，grid 表示各区间末采样。
- runs.csv、summary.csv 汇总七组主实验及 5120 个神经元末步对照的计时、秩与谱。first 与 end 分别表示首步必采、仅读末步。时间单位为秒。其余五组额外区间末对照共用前向过程，不单列可比用时。
- predictions.csv 给出测试集原始索引、标签和预测。paired.csv 对同一样本在两套规则下的判断配对。共用的基线在两套规则下各有一行，不要重复计作独立实验。
- results/ 和 interval/ 含各次拟合的日志与验证、测试预测。results/ 内还有 24 份标准化训练 Gram 的全部特征值，降序保存。训练特征矩阵按运行过程生成，未收录约 4.6 GiB 的临时文件。
- alignment.csv 给出训练标签 CKA。first_step.csv、first_hist.csv 统计 5120 个神经元在首步的活动。tap_activity.csv 按时间点统计非常数列。图表见 figures/。split_ids.npz 是论文主实验的原始划分，labels.npz 与其顺序相同。
- 样本为官方 MNIST 训练集的两个不相交子集及官方测试集的子集。训练 10000、验证 3000、测试 2000。验证和测试无调参步骤。数据由 data_prep.py 从 Keras 的 MNIST NPZ 文件读取并核对 SHA-256。与 PyTorch CUDA 原主实验采用同一抽样分布，NumPy 随机数流不同。
- 计算用 CPU，时间含参数生成、预编码稀疏事件的前向模拟、标准化和岭求解。已提前生成所有输入事件。主训练为 6 线程，部分时间有后台谱诊断和额外对照任务。RSS 取 Linux 训练进程峰值，未测 GPU。原 GPU 训练时间含在线编码，不能直接与本实验相比。

## 重跑

建议 Linux、Python 3.12、GCC 及 OpenMP。使用 pip install -r requirements.txt。原运行使用 NumPy 的 PCG64 和 SciPy，CPU 为 Xeon Platinum 8573C。预留约 7 GB 空闲硬盘、6 GB 可用内存。预计同级 CPU 顺序运行约 12 至 25 分钟，取决于硬件和系统负载，另计下载时间。Windows 建议在 WSL 中运行。纯 NumPy 路径适合小规模核查，矩阵乘法的求和顺序可能改变个别临界发放。

Notebook 在新文件夹复制源码后按以下顺序执行。手动重跑也请在空目录中复制所有 .py、lif.c 和 split_ids.npz。run.py 按结果文件跳过已完成的配置。data_prep.py 会下载约 11 MB 的数据，也可预先将 mnist.npz 放到 data/ 下。

    python data_prep.py
    python check.py
    python run.py
    python spectrum.py
    python interval.py
    python summarize.py
    python diagnose.py
    python verify_first.py
    python figures.py

check.py 在种子 11 的前 8 个训练样本对照独立 NumPy 逐步实现，并核对划分及前缀。verify_first.py 对三个种子的全部 10000 张训练图像直接求首步响应并与实际特征核对。interval.py 在每组固定参数下共享宽网络计算，仅替换第一块采样坐标，实测所有保留坐标逐项一致。数值秩按奇异值相对阈值 1e-6 计算，另存 1e-4 结果。有效秩使用 Gram 特征值的归一化熵指数。代码不包含超参数搜索或选择最佳种子的步骤。
