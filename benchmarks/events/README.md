# 事件相机三项同结构基准

在本目录启动 Jupyter，打开 RSFM_vs_SG.ipynb。默认只复算归档的测试预测、时间和配对检查点，无需下载数据。Notebook 末尾可以自行打开从原始数据重训的开关。

## 目录与运行

- results/ 下的 POKER、NMNIST、Gesture 是本稿实测记录。每项含 config.json、runs.csv、checkpoints.csv、predictions.csv、pairs.csv 和 summary.csv。
- cache/ 中的 CSV 逐条记录样本标识、标签、参与者和实际划分。重新预处理时会生成同名 NPZ。原始事件包和输入张量不随代码分发。
- summary/ 保存三任务合并表、逐次数据、配对达标表、90% 门槛核对、轨迹图与双语 TeX 表。每条预测的 prediction 为验证选轮，last_prediction 为固定末轮敏感性分析。SG 的训练时间包含所有 8 轮。标准差取三次样本标准差。
- 数据预处理使用 Python 3.12、NumPy 2.3.5。运行建议 Python 3.11 或以上，安装 numpy、pandas、matplotlib、torch、jupyterlab。实测为 torch 2.7.1+cpu，四线程。原始数据下载约 4.3 GB，建议至少预留 7 GB 磁盘。CPU 从头运行约数分钟至数十分钟，取决于硬件。仅复算日志通常几秒。
- 可在此目录依次运行以下命令。只运行一个任务时在 download.py 后添加任务名，在 prepare.py 后添加 data 和任务名，在 benchmark.py 后添加任务名，区分大小写。以新运行的目录为参数调用 analyze.analyze 即可离线汇总三项完整记录。

```bash
python analyze.py
python tables.py
python threshold.py
python download.py
python prepare.py
python benchmark.py
```

每次训练保存到 runs/时间戳/。审读归档前请保留 results/ 不变。脚本以文件所在目录为根。训练前先用临时模型核对初始参数、一批样本的输出和 SG 的参数更新。随后从相同种子重新初始化计时。SG 使用原 MNIST 代码的替代导数、硬复位、时间展开、验证选轮、Adam 及读出缩放，RSFM 使用训练集列标准化、全局维数缩放、截距和岭惩罚。只有两种方法的隐藏结构、脉冲动力学、初始化、采样和读出尺寸匹配，训练参数数目与读出拟合规则不同。

## 数据来源和预处理

- N-MNIST 来自 Orchard 等，https://doi.org/10.3389/fnins.2015.00437 。记录来自 https://www.kaggle.com/datasets/khoahongg/n-mnist ，下载为 kag.zip。使用标准训练和测试目录，逐类抽取 1000/300/200，测试仅取自 Test。每个像素极性分开，2 × 2 空间合并，前 300 ms 以 10 ms 分箱，维度 578。源数据声明见 https://www.garrickorchard.com/datasets/n-mnist 。
- DVS Gesture 来自 Amir 等，https://doi.org/10.1109/CVPR.2017.781 。Tonic 的 ibmGestureTrain.tar.gz 和 ibmGestureTest.tar.gz 使用 Figshare 文件 38022171 及 38020584，校验 MD5。保留 11 类，用户 1–20/21–23/24–29 互斥。首 1500 ms 以 50 ms 分箱，4 × 4 空间合并，维度 2048。
- POKER-DVS 来自 Serrano-Gotarredona 与 Linares-Barranco，https://doi.org/10.3389/fnins.2015.00481 。保留 Tonic pips_train.tar.gz 和 pips_test.tar.gz 固定子集，每类抽两条训练记录做验证。样本相对时长分成 30 个箱，坐标范围 35 × 35，极性分开，维度 2450。仅限非商业研究，并在相关报告中注明原始来源。https://www.imse-cnm.csic.es/neuromorphs/resources/event-based-vision-databases/poker-dvs-database/
- 下载地址和校验值见 download.py。若镜像变更，可把同版本文件手动放到 data/。使用不同版本时请核对实际划分和文件哈希，不要将重新训练的时钟与原记录拼接。
