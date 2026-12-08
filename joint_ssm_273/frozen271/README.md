# 第 271 批冻结主干分类参照

从 `joint_ssm_273` 目录运行。使用上层的五个骨干、数据读取、扫描内核、作者选优和 30 份成员表。本目录保留第 271 批的参数名、建模顺序、逐变量回写与批量回写分支、两阶段训练。原实验来自 267、268、270 和 271 的配对记录。无需下载原工作区、旧模型或旧实验目录。请在完整仓库中运行，单独复制本目录会缺少上层依赖。

## 先核对实现

按[环境说明](../README.md)准备 Linux、PyTorch 和 Triton。拉取更新后，从仓库根目录进入 `joint_ssm_273`。正在运行旧任务时请在独立工作树做核验，以保留运行版本。

```bash
cd joint_ssm_273
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python frozen271/check.py
# 全部骨干另需固定的官方 Mamba 内核，已经装好时跳过安装
python prepare_mamba.py
python frozen271/check.py --all
```

第一条检查命令不需要数据集、训练权重或 Mamba 内核，需要 CUDA。它核对 150 份配置摘要，在 RacketSports、NATOPS、FingerMovements 的 LRU 配置上运行固定的合成输入。先确认零回写时主路输入逐位相同，再临时设图读出半矩阵为 0.25 I，用原实现生成的 [probe.json](probe.json) 检查关系状态、回写增量、logits 和两个梯度张量的抽样点。最后把同一组参数映射到 273/ref，在 eval 下对照完整状态、主路输入和 logits。该映射只在检查进程中发生。历史标签、预测、原始数据和训练权重均不发布。

`--all` 还会逐一核对 150 个纯骨干初始化、145 个非空图分支初始化。预计末行如下。

```text
OK: 150 configuration checks, 150 model starts, 3 numeric probes
```

使用真实数据核对训练集首轮顺序、零回写和反向传播，无参数更新。将 UEA 指向包含各数据集目录的本地路径。

```bash
export UEA=/path/to/UEA
python frozen271/train.py --data-root "$UEA" --datasets RacketSports NATOPS Handwriting \
  --cores lru mamba2 linoss_im lrc_real mamba3 --check
```

## 需要重训时

以下命令会启动两个阶段，输出到独立目录。没有给实验端新增任务。要做完整对照可将数据集改为 `--datasets all`，骨干列表同上。

```bash
python frozen271/train.py --data-root "$UEA" --datasets RacketSports --cores lru \
  --out runs/serverA-271-v1
python sync_progress.py --run serverA-271-v1 --out runs/serverA-271-v1
```

同命令从完整 epoch 恢复。每个数据集和骨干分别保存 `pure` 及 `no_feedback`。两份 best.pt 各自只含该阶段可训练参数。加载时先用 `backbone` 建模，`restore` 纯权重，紧接着用 `attach` 构造冻结模块，再 `restore` 图权重并 eval。先加载主干才能正确缓存卷积核。不要从 273 的 ref 断点接续，也不要在旧结果目录运行。

## 逐层实现

符号 B、T、V、N、G 分别为批大小、时间长度、总变量数、至少属于一个子图的变量数、子图数。所有状态逐样本从零开始。入口见 [model271.py](model271.py) 的 `backbone`、`attach`、`Frozen271.forward` 和 [train.py](train.py) 的 `stage`。

1. **固定子图**　[configs](../configs/) 的 members 是 241 保留中心后的实用有序成员表，变量下标从零开始。按组在列表中的位置建立每个变量的归属槽，组内通过二值关联矩阵 M[G,N] 聚合。重复归属保留，组内无自环，所有有序异成员对均参与。中心无额外权重。没有 256 的附加路径衰减或补中心，不再评分、重采样或学习边。Libras 无组，仅执行 pure。这里只复用 30 集已选图，未移植新数据集的离线选图流程。
2. **主卷积与因果编码**　X[B,T,V] 经无偏置 Conv1d，128 输出，same 和 replicate 填充。图侧使用冻结主卷积权重的变量切片 W[:,i,:]，先左乘共享的 [16,128] 矩阵，得到每变量 [16,K] 卷积核。输入先乘有效掩码，仅在左侧复制 K−1 项，再按变量分组卷积，得到 [B,T,N,16]。K 取配置 num_kernels。图侧与主路同时间索引，感受野不同。
3. **变量与关系状态**　16 维无仿射 LayerNorm 后，用无偏置 Linear(16,160) 切成五个 32 维字段。前两块经 tanh 得 v、k，第三块 sigmoid 得 a，第四块反馈恒零，第五块先在组内求均值再 sigmoid 得 b。门都是逐通道的。以下计算逐元素进行，参考实现与 Triton 内核见 [relational_scan_266.py](../relational_scan_266.py)。

```text
s[g,t] = sum(i != j in g) h[i,t-1] * k[j,t] / (|g| (|g|-1))
r[g,t] = b[g,t] * r[g,t-1] + (1-b[g,t]) * s[g,t]
h[i,t] = a[i,t] * h[i,t-1] + (1-a[i,t]) * v[i,t]
R[g,t] = LayerNorm(r[g,t]) * valid[t]
```

每个变量一份 h，每个子图一份 r，状态均为 32 维。历史变量与当前键相乘，首步关系为零。无效时刻两种保留门置 1，内部状态保持，输出为零。关系状态仍参与回写，关闭的只有 r 到 h 的反馈。不存在额外的 GNN 分类头或图 CE。

4. **按变量回写**　例如 RacketSports 有 [3,0,4,5]、[4,0,1,2,3,5] 两组。变量 0、3、4、5 各自使用独立的 64→128 线性层，变量 1、2 分别用 32→128。变量 i 的 dᵢ 组关系按槽顺序并列，得到 32dᵢ 维，专属无偏置投影得到 pᵢ。时间侧 cᵢ 是主路 same 卷积中变量 i 的 128 维贡献。共享 read_pair 权重 [128,256] 拆为 Wt 和 Wg。

```text
uᵢ = Wt cᵢ
δᵢ = SiLU(uᵢ + Wg pᵢ) − SiLU(uᵢ)
tokens = Dropout(Conv_same(X) + sumᵢ δᵢ + PE)
```

Wg 初始全零。未覆盖变量仍参与原主卷积。267 来源用逐变量回写，其他来源在 N≥7 时按相同归属数打包做批量乘法，投影仍逐变量独立。可训练参数量为 128×16 + 16×160 + 32×128×Σᵢdᵢ + 256×128。RacketSports 合计 78,336。
5. **分类**　tokens 只过一次位置编码和输入 dropout，进入一个 128 维时间骨干，随后 LayerNorm 和 SiLU。池化支路先将每步映射到 8 维，在这 8 个值上取最大值，再沿时间 softmax。分类支路用 dropout 和无偏置线性层得到每步 logits。两者相乘后乘有效掩码，再沿时间求和。最终仅有一个交叉熵。五个时间核及共用外壳见 [model.py](../model.py)，并非五篇论文各自的完整网络。

## 训练和核验范围

| 项目 | 271 冻结版 | 273/ref 联合版 |
|---|---|---|
| 入口 | frozen271/train.py | run.py --arms pure ref |
| 起点 | 先训练 pure，再加载其选优参数 | 两个模型由配对的纯骨干初值分别开始 |
| 图侧卷积核 | 缓存选优卷积的切片，停止梯度 | 每步读取实时卷积核，可反传 |
| 图侧初始化 | 267/268 与补齐的 LRU 延续主干随机流，其余三种新核在构图前重置 | 逐层按名字独立设种子 |
| 第二阶段 | 整个纯模型含嵌入和分类头保持 eval，冻结参数，允许梯度穿过主路到图模块 | 骨干和关系模块都在 train 模式，dropout 开启 |
| 优化 | 图编码及状态投影一组，各变量投影及 read_pair 一组。分别 RAdam、分别裁剪到 4 | 全模型一个 RAdam、整体裁剪到 4 |
| 微批 | pure 训练用完整 batch，增强按配置 micro 累积，原 batch 仅更新一次。两组评估同切片 | 默认完整 batch |

沿用上层预处理和配置，seed 2021。每个训练阶段分别从相同种子启动，检查首轮顺序摘要及两阶段共同轮次顺序。TEST accuracy used for checkpoint selection。每轮两次 TEST，第一次按准确率减 1e−5 倍各批交叉熵算术均值选优，同分替换并清零，连续 10 轮更低或满分停止，第二次报告。TEST 参与选择，存在选择偏差。

[archive.json](archive.json) 保存来源批次、配置、原分支初值、首轮训练顺序及历史纯模型选优后状态的摘要。结果中的 matches_historical_base 只比较新训练选中主干与历史主干的状态哈希。为 false 时应单列权重差异。通过结构核验无法保证不同设备重训的最佳轮次和准确率完全相同。

设计端用原归档纯骨干和非零分支权重，在 RacketSports、NATOPS、Handwriting 上逐一回放五个骨干。原实现与本目录实现同次运行的 5,910 份分类输出逐项相同。相对历史保存的 logits，最大绝对差约 0.000541，类别改判 0。此核验未重新训练 30 集。
