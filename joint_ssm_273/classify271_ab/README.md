# 两层 271 的 A / B 监督分类对照

这份入口把设计端聚类试验里的两种图分支接到 UEA 分类器上。模型、训练及选优均可从本仓库运行。所需外部输入是 UEA 原始数据和既有的五主干环境。无需聚类权重、实验归档或设计端路径。

| 版本 | 命令名 | 第二层组内消息传递 | 第二次与组记忆逐元素相乘的对象 | 相对共同父版新增参数 |
| --- | --- | --- | --- | ---: |
| A | `raw` | 1 轮 | 第一层交互前的 32 维成员特征 v | 0 |
| B | `deep` | 同一时刻 3 轮 | 第一层输出 z₁ | 2,048 |
| 可选共同父版 | `gnn` | 1 轮 | 第一层输出 z₁ | 0 |

A 仍然用 z₁ 生成第二层的写入。B 三轮共享当前接收键，分别学习三张 32×32 矩阵，只有末轮汇总更新 R₂。两个版本都保留两次成员交互和两次线性投影。每个时刻只向主路写回一次。

## 从仓库根目录开始

使用 [原分类环境](../README.md#在另一台机器运行)，Linux 或 WSL2，Python 3.10，PyTorch 2.9.1+cu128，Triton 3.5.1。先记录当前提交。已安装固定版本 Mamba 内核的机器可直接复用。

```bash
git rev-parse HEAD
cd joint_ssm_273
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export UEA=/path/to/UEA
# 目录应包含 $UEA/RacketSports/RacketSports_TRAIN.ts 和对应 TEST.ts
python classify271_ab/check.py
python classify271_ab/train.py --data-root "$UEA" --datasets RacketSports --cores lru --check
```

第一项检查显式逐边计算、串行递推、梯度、分块、因果性与组间隔离，CPU 即可运行。第二项使用真实分类配置，校验纯主干和 271 原分支初值、首轮 TRAIN 顺序、零回写一致性、非零回写时的分类梯度。只在临时模型上打开读出检查反向传播，不更新参数。正式训练会重新建模。

### 运行 A、B

下列命令从头联合训练。默认只跑 `raw deep`。一个数据集和一个主干先做 A，再做 B，输出到独立目录。同一命令可恢复上一个完整 epoch，已完成且校验通过的项目会跳过。

```bash
OUT=runs/server-271ab-v1
python -u classify271_ab/train.py --data-root "$UEA" --out "$OUT" \
  --datasets RacketSports --cores lru --arms raw deep
python classify271_ab/pairs.py --out "$OUT" --expect 1
```

换数据集、主干或规模时，在运行前确定名单，使用单独的输出目录。以下是可选示例，未由设计端派发。Mamba-2 和 Mamba-3 需要上层的 `python prepare_mamba.py` 提供固定版本源码。参数 `--shard I N` 按数据集和主干分片，编号从 0 开始，同一对 A、B 始终同卡。多卡时各进程的名单与顺序保持一致，每卡用不同的 I。

```bash
# 示例为上轮六集、五主干，合计 30 个分类配对
OUT=runs/server-271ab-six
python -u classify271_ab/train.py --data-root "$UEA" --out "$OUT" \
  --datasets RacketSports NATOPS FingerMovements Epilepsy HandMovementDirection ArticularyWordRecognition \
  --cores lru linoss_im lrc_real mamba2 mamba3 --arms raw deep
python classify271_ab/pairs.py --out "$OUT" --expect 30 --csv "$OUT/paired.csv"
python sync_progress.py --run server-271ab-six --out "$OUT/joint" --write
```

- 完整范围用 `--datasets all`，五主干共 150 个位置。Libras 没有子图，5 个位置沿用同条件 Pure 并单列。A/B 只在 145 个非空位置分别训练，汇总用 `--expect 145`。空图不虚构两次成绩。预试不含 BasicMotions。
- 若另需从头训练同条件纯主干或一轮 GNN 父版，可显式加 `--arms pure gnn raw deep`。新训练的结果按组名分别输出。默认只比较 A 与 B。
- 进度命令仅改本地 SYNC.md 中指定区段。各机器、训练方式和范围用独立短名。完成后回传实际提交、名单、环境、微批、失败项和逐集 CSV。勿提交数据与权重。

### 冻结分类器的可选入口

本次仅交接代码。此前冻结重建头的授权只适用于聚类。分类冻结实验在单独确认后使用 `--mode frozen --pure-root "$PURE"`，其中 `$PURE` 指向已完成的 [271 纯分类器根目录](../frozen271/README.md)，其下为 `数据集/主干/pure/`。要求有 `manifest.json`、`metrics.json`、`history.json` 和 `best.pt`。每次先校验配置、数据、选优记录及权重摘要，A 与 B 分别加载同一份纯分类器，冻结嵌入、SSM、池化和分类头，只训练新图支路及回写。缺失或不匹配时停止。不要把聚类权重或重建头传给该入口。汇总时用 `pairs.py --mode frozen`，进度路径换成 `$OUT/frozen`。

## 从子图到分类

```text
输入序列
  ├─ 主路卷积产生 128 维时间嵌入
  └─ 同一卷积的逐变量切片 → 16 维因果编码 → 32 维成员特征 v、键、保留门
       ↓
     原 271 组内有向异成员对均值 → 沿时间更新 R₁
       ↓
     z₁ = P₁(v ⊙ LN(R₁))                每个 (子图, 变量) 单独保留
       ↓
     z₁ 生成第二层成员状态、接收键、保留门
       ├─ A   1 轮 GNN → 成员均值 → 更新 R₂ → z₂ = P₂(v  ⊙ LN(R₂))
       └─ B   3 轮 GNN → 成员均值 → 更新 R₂ → z₂ = P₂(z₁ ⊙ LN(R₂))
       ↓
     [z₁, z₂] 共 64 维 → 按同一变量的所属子图顺序拼接 → 逐变量投影到 128 维
       ↓
     原 271 共享投影与变量增量求和 → 加到主路卷积输出 → 位置编码与 dropout
       ↓
     时间主干 → 原分类池化与分类头 → 一份交叉熵
```

使用 [configs](../configs/) 中原分类任务保存的有序成员表。它与无标签聚类的成员表可能不同。组内所有有向异成员对均可传递，无自环、无跨组发送。第二层在每个时刻以该组各成员上一步的状态为初始消息。第 ℓ 轮的边系数为 `2 sigmoid(〈Wℓ RMS(kᵢ), RMS(xⱼ)〉 / √32)`，收到的消息按其他成员数取均值，再与当前接收键逐元素相乘。下一轮发送刚收到的向量。保留门递推沿时间执行，两份组记忆每个时刻各更新一次。实现见 [关系分支](relation.py) 与 [分类接入](classifier.py)。

回写沿用 [271](../frozen271/model271.py) 的 `SiLU(uᵢ + qᵢ) − SiLU(uᵢ)`。uᵢ 来自变量自己的卷积贡献，qᵢ 来自该变量读出的图表示。按变量求和后一次性加入主路。主路保留全部变量。图读出半矩阵零初始化。各变量端口原有 32 维列全部保留，第二个 32 维块用相同随机流初始化。A/B 的共同可训练参数逐项核对。B 的额外矩阵初值为零，初始有效边系数为 1。

## 设计端移植核验

设计端使用父提交 `6d03af150a45` 的原分类依赖和有序成员表。Linux 的 PyTorch 2.9.1+cu128 与 Triton 3.5.1 环境通过原始初值检查。Windows PyTorch 2.7.1 的原始主干摘要不一致，该环境只做数学核验，不作为分类训练起点。

- 原始六集、五主干、两版本的 60 份联合聚类图权重仅用于本地对齐。每份取原 TRAIN 拟合区前两条序列，第二条尾部遮三步。迁移前后的 64 维图分支输出最大绝对误差为 8.05×10⁻⁷。使用上轮成员表验证分支计算，正式分类读取本仓库的分类成员表。
- 分类配置 150 份，非空图 145 对。检查了各对公共参数初值、第二层成员顺序及 2,048 的参数量差。三个原始分类数据集 RacketSports、NATOPS、Handwriting 的五主干 A/B 共 30 项通过了 `--check`。
- 用合成数据核对了联合训练入口、选优、完整轮次断点恢复、重复运行跳过、进度同步与错配拒收。以上都是代码核验，尚无本次正式分类准确率。

## 训练和结果判断

- [训练入口](train.py) 使用仓库原生 LRU、LinOSS-IM、实对角 LrcSSM、Mamba-2、Mamba-3 SISO，seed 2021。沿用配置中数据规范化、轮数、batch size、学习率、RAdam、权重衰减和裁剪。联合训练使用实时主卷积，优化器覆盖整个模型。冻结方式的图编码与读出分别优化和裁剪。
- 大图按组、批内时刻分块计算完整邻边，必要时反向重算。MotorImagery、PEMS-SF、DuckDuckGeese 默认微批 1，其他数据集用配置 micro。微批损失按样本占比累加，每个原始 batch 更新一次。若需修改 `--micro`，另开目录，两组一致，不能直接拼接不同微批的成绩。大图的实际吞吐与峰值显存需实验端确认。
- **TEST accuracy used for checkpoint selection**。每轮两次 TEST，第一次按准确率减 1e−5 倍批均交叉熵选优，持平或更好保存。连续 10 轮更低或准确率达到 1.0 停止。第二次给出报告值。TEST 参与选优，存在选择偏差。
- [配对汇总](pairs.py) 校验权重、选优、共同轮次顺序、初始主干、公共图参数、数据与成员表。按数据集和主干等权，报告两组 TEST 正确数、准确率、B 减 A 的百分点差和胜平负。方向在不同主干上相反时分开报告。A 更好时优先保留原成员读出方案，B 更好时保留三轮组合方案。若差距小、相互抵消或证据不足，优先保留较浅的候选供后续核对，不宣称等效。
- A 和 B 同时相差读出对象和传播深度。要分别归因，A 与 `gnn` 比较后续读出，B 与 `gnn` 比较组内传播。与 Pure 比较才回答整体结构是否有增益。该对照不单独证明关系历史的贡献。聚类的 ARI、NMI、匹配 ACC 与分类 TEST 准确率分别记录。
