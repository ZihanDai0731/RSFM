# RSFM 实验复现说明

[英文主页](README.md) · [数据下载和训练步骤](REPRODUCING.md) · [逐图逐表索引](PAPER_MAP.md)

## 先看论文数字

建议用 Python 3.12 新建虚拟环境。解压后进入包含本文件的目录，依次运行以下命令。

~~~bash
python -m pip install -r requirements.txt
python verify.py
python plot_results.py
~~~

环境装好以后，这两项检查均可离线运行，无需 GPU。第一条 Python 脚本检查原始记录的 SHA-256，按种子重算结果。第二条会先核验再重绘论文图 2–19。图 1 是网络结构和证明示意图，保留在论文工程里。重绘结果与论文终稿的排版细节可能不同。

| 检查内容 | 运行后查看 |
|---|---|
| 四个数据集的测试准确率和训练用时 | generated/benchmarks/overview.csv |
| 每个种子的准确率、选模轮次、验证曲线 | generated/benchmarks/runs.csv 和 checkpoints.csv |
| 首次达到配对目标的轮次与秒数 | generated/benchmarks/matches.csv |
| 30 个宽度、每个宽度 32 次试验 | generated/widths.csv |
| MNIST 固定特征维度的 39 次拟合 | generated/ablation.csv |
| 三个 toy 实验和四种事件顺序的分数 | generated/toys.csv 和 order_margins.csv |
| 附录 S6 的四种 CPU 配置 | generated/validation_pairs.csv |
| 18 张实验图 | generated/figures/ |

完整训练时间用 SG-SNN 训练八轮的平均耗时除以 RSFM 一次拟合的平均耗时。配对达标时间计入验证，用相同种子下 RSFM 的验证正确数作目标。12 组中有 10 组双方达标，RSFM 均先达到。另两组 SG 在八轮内没有达到目标，保留空值。POKER-DVS 的 SG 按验证集最早最佳轮次选模为 80%，固定第八轮为 100%。MNIST 主实验保留了汇总和逐轮记录，未保存测试集逐样本预测。

## 从头运行

- 三个合成任务用 `python -m pip install -r requirements-toys.txt` 安装依赖，再运行 `python run_toys.py all`。也可将 all 换成 static、sync、order 中的一个。结果会写入新的时间戳目录并与存档比较。安装 JupyterLab 后也可逐格运行各 Notebook。
- 理论实验先执行 `python theory/prepare_panel.py`，再打开 theory 下的 Notebook。原始文件名中保留了旧标识 RanSNN，这里对应本文的随机特征模型。
- 四项主实验从 benchmarks 进入。MNIST 使用 mnist 中的 Notebook。三个事件任务进入 events，按下载、分箱、训练的顺序执行，参见[事件数据说明](benchmarks/events/README.md)。
- 固定维度实验见 [ablation](ablation/README.md)。建议先读归档，然后在空目录重跑，避免跳过已有记录。首步采样与均匀采样在 M=64 时重合。
- 完整 MNIST 的四个 CPU 实验在 extended 下。M=128 和 1024 共用一个 Notebook，分别使用 full 和 wide。另两组分别在 M2000 和 M3000 中，使用 large。四组均设为 CPU、四线程。

主 MNIST 和各项 CPU 实验的 PyTorch 版本不同，请分别建环境。原始数据由对应脚本下载。定时实验的具体秒数随设备及系统负载变化。旧版报告 Notebook 的局部图号只用于该报告，核对论文请使用逐图逐表索引。
