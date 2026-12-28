# 多变量时序分类 · 关系记忆与 SSM 从头联合训练

**[271-106 · 独立关系记忆与协同读取](s271_106/README.md)** 包含 102、105 参照、直接读取与一层 GNN 协同读取，附最小示例与合成测试。本次交付不启动训练。

**[271-77B 基础版 · 有向边变化与当前关系配对](s271_77b/README.md)** 提供参考实现、分类与连续任务接口、梯度检查及[设计端结果与逐项 CSV](results/s271-77b/seed2021/README.md)。UEA 扩测已暂停。

**[271-76 基础组 · 原 271 写回与主路直接监督](s271_76_base/README.md)** 提供可接入已有 SSM 的模块、逐层公式与分类和重构的最小示例。

**[271-21 与 271-46 · 双视图聚类](cluster271_21_46/README.md)** 用两套拟合分组在 TRAIN 联合表示中选择起点，新样本只运行 46。包含两套图支路、冻结重建入口、独立评分与六集五主干的配对成绩。

**[271-32 · 子图内按接收成员保存关系历史](classify271_32/README.md)** 提供原 271-32 图分支、A3 分类适配、初值与梯度核验、可选配对入口。尚未安排分类训练。

**[A3 与四种回写分类对照](classify271_a3/README.md)** 包含结构公式、联合和冻结入口、检查与配对导出。

**[两层 271 的 A/B 监督分类入口](classify271_ab/README.md)** 支持同一分类主干下比较 A 的原成员读出与 B 的三层组内 GNN。两版使用独立目录，原有入口和队列不变。

**第 271 批冻结参照已单独提供。** 查看 [271 代码与核验步骤](frozen271/README.md)，在本目录执行 `python frozen271/check.py` 可对照原版数值与 273/ref。`run.py` 仍用于第 273 批联合训练。

当前版本为第 273 批。先看 [SYNC.md](SYNC.md) 了解两台机器的任务分工、已完成的对照和结论。代码可在本目录独立运行，不依赖仓库原训练入口、作者最佳权重或旧实验目录。

[第 277 批的两种关系状态更新](relation277/README.md) 分别以 271 冻结版与 273/ref 联合版为参照。见[配对小试入口和核验方法](joint277/README.md)。现有 273 联合训练入口未改动。

## 在另一台机器运行

在 Linux 或 WSL2 的 NVIDIA CUDA 环境下运行。本机核对环境为 Python 3.10、PyTorch 2.9.1+cu128、Triton 3.5.1。建议用独立虚拟环境，不额外安装 causal-conv1d 或其他版本的 mamba-ssm。

```bash
git clone https://github.com/zz-grade/Graph_MTS_Mamba.git
cd Graph_MTS_Mamba/joint_ssm_273
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export UEA=/path/to/UEA
python run.py --data-root "$UEA" --cores lru --arms pure ref --check
python run.py --data-root "$UEA" --cores lru --arms pure ref --out runs/serverA-273-v1
```

自行准备官方 UEA 多变量分类数据。上面两条命令默认读取 `$UEA/RacketSports/RacketSports_TRAIN.ts` 和同目录的 `RacketSports_TEST.ts`。保留原始文件的换行符和变量顺序。三集试验校验原文件 SHA256。数据、检查点及本机缓存不随仓库发布。预处理在临时目录创建磁盘映射，大数据集可把 TMPDIR 指向空间足够的本地盘。

Mamba-2 和 Mamba-3 另需以下一步。脚本下载 [官方固定版本](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa) 的 Python 内核并验证归档哈希。也可用 `python prepare_mamba.py --archive /path/to/mamba.tar.gz` 指定同一提交的 GitHub 源码归档。安装仅写入本目录的 mamba_ssm，保留上游许可证，跳过无关扩展的顶层导入。

```bash
python prepare_mamba.py
python run.py --data-root "$UEA" --cores lru mamba2 linoss_im lrc_real mamba3 --check
python run.py --data-root "$UEA" --datasets RacketSports NATOPS Handwriting \
  --cores lru mamba2 --arms pure ref enc8 enc32 state16 state64 read32 read64 \
  --out runs/serverA-273-v1
python sync_progress.py --run serverA-273-v1 --out runs/serverA-273-v1 --write
git diff -- SYNC.md
```

第二条为运行检查。第三条会实际从头训练 6 个纯模型及 42 个联合模型，已有相同条件的已完成项会跳过。只需默认对照时用 `--arms pure ref`。用 `--datasets all` 读取全部 30 份配置。全套联合训练尚未验证显存和耗时，尤其是 DuckDuckGeese、PEMS-SF 与长序列。显存不足时可另设输出目录并用 `--micro 1`，按样本比例累积梯度后更新一次。该选项会影响数值与 dropout，配对两组需一致。配置里的 micro 仅是历史参考，默认采用完整 batch。

## 模型与可改动位置

```text
X ── 主卷积 ────────────────────── 加法 ─ 位置编码与 dropout ─ SSM ─ 分类
  └─ 同一卷积核的变量切片 ─ 因果编码 ─ 变量历史与当前键 ─ 子图关系记忆
                                                       ↓
                            按变量投影并求和 ← 取回所属子图的状态
```

- [model.py](model.py) 中 Classifier 和 Extended 定义纯骨干。输入嵌入及读出宽度固定为 128，时间主路为 LRU、Mamba-2、LinOSS-IM、实对角 LrcSSM 或 Mamba-3 SISO 中的一个。它们共用分类外壳，不能直接代替各论文的完整模型。
- [configs](configs/) 保存 30 集的固定有序成员、训练参数和骨干初值摘要。按原始变量从零编号，允许子图重叠。训练时不重采样。仅对覆盖的变量计算关系，所有变量均进入主路。Libras 的成员表为空，增强项跳过，需保留 pure。这里只复用已选好的子图，不包含重新给新数据集评分、选图的流水线。
- Joint.signals 使用实时主卷积权重和共享投影，按变量做左侧复制填充的因果卷积。主路卷积仍为 same。编码经 LayerNorm，生成候选值 v、键 k、保留门 a、预留反馈通道、组保留门的原始值。v 和 k 经 tanh，a 经 sigmoid，组门 b 在成员原始值求均值后再经 sigmoid。初始状态为零。
- [relational_scan_266.py](relational_scan_266.py) 的 reference 给出直接实现，Coupled 是 Triton 前反向。在时刻 t 对每个组的有序异成员对取均值，使用上一步变量历史和当前键。按通道运算，利用乘积展开扣除自环。

```text
s[g,t] = mean(i != j in g) h[i,t-1] * k[j,t]
r[g,t] = b[g,t] * r[g,t-1] + (1 - b[g,t]) * s[g,t]
h[i,t] = a[i,t] * h[i,t-1] + (1 - a[i,t]) * v[i,t]
```

- 关闭反馈指 r 不参与 h 的更新。保留第五组投影的原始布局，第四通道置零。填充时间点不更新状态。组状态经 LayerNorm，按变量 i 所属组的固定顺序并列，分别投影到 f 维，再用共享 graph_read 映射到 128 维得 q。主卷积中该变量的时间贡献经 time_read 得 u。回写量为所有覆盖变量的 `SiLU(u+q) - SiLU(u)` 之和，在位置编码前加入主路。图侧最后一层初始为零，初始输出等于纯骨干。
- 默认 ref 中 e=16 为变量编码宽度，r=32 同时控制变量与关系记忆，f=128 为回写中间宽度。最终加法固定为 128 维。其他预设只改一个量，见 model.py 的 ARMS。训练共用一次交叉熵，主干与增强层同时优化。没有冻结或读取旧模型。

## 复现、选优与断点

使用原始十进制序列，按样本和通道线性插值，TRAIN、TEST 各自以 float64 估计逐变量均值和样本标准差，归一化后转 float32 补零。EthanolConcentration 沿用额外标准化。固定 seed 2021，校验历史主干初始摘要和三集两骨干可核对轮次的训练顺序。RAdam、全局梯度裁剪 4、最多 100 轮。不同 GPU 或内核可能产生小幅差异。

**TEST accuracy used for checkpoint selection**。每轮两次 TEST，第一次用准确率（0 到 1）减去 1e-5 倍的 TEST loss 选优，loss 为各批平均交叉熵的算术平均。同分覆盖且计数清零，连续 10 轮更低或准确率达到 1.0 停止。第二次用于报告。此协议存在测试集选择偏差，不是独立泛化评估。

每个任务在 `输出目录/数据集/骨干/组名` 保存 manifest、逐轮历史、断点、最佳权重、logits 和 metrics。相同命令接续上个完整 epoch。修改源码、数据或参数后使用新输出目录。请勿同时写同一任务。进度同步命令只读取本地记录、验证最佳权重并更新 [SYNC.md](SYNC.md)，不传权重、不自动推送。MambaSL 嵌入实现的许可见 [MambaSL.txt](MambaSL.txt)。
