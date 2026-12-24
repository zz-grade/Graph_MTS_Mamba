# 271-77B 基础版 · 在组内汇总之前保留有向边的变化

[TEST 成绩与覆盖范围](../results/s271-77b/seed2021/README.md) · [模块](block.py) · [无数据检查](example.py) · [父结构 271-76](../s271_76_base/README.md)

当 AB 变弱而 BC 变强时，两条边的平均值可能几乎不变。77B 给同一组中的每条有向边保留最近两次变化，在求组均值之前将变化与当前交互逐通道相乘。旧的成员状态、组状态和 SSM 都保留。M 只负责局部变化，跨更长时段的信息仍由成员状态、组状态与 SSM 传递。这个设计允许区分上述情形，任务收益要另看配对结果。

```text
x ── 原输入卷积 U ────────────────────────────────────────────┐
│                                                             │
└── 逐变量取证 → 旧发送状态 × 当前接收特征 → 有向边 E          │
                                             ├→ 组均值 J       │
                                             └→ 变化 M × G     │
                                                   ↓          │
                                             组均值 → 投影 C   │
                                                   ↓          │
                 组状态递推 ← J + C ────────────────┘          │
                     ↓                                        │
             按变量读组状态 → 逐变量非线性增量求和 ────────────→ ＋
                                                               ↓
                                               位置编码与 dropout → SSM → 原任务头
```

## 如何接入

在 `joint_ssm_273` 目录，使用仓库现有的 PyTorch 环境执行 `python -m s271_77b.example`。示例通过仓库的 `model.Classifier` 构造 LRU，需要该文件依赖的 Triton。模块本身只依赖 PyTorch 和同级 `s271_76_base`。示例使用合成张量检查梯度，没有优化器更新。

```python
from model import Classifier
from s271_77b import S27177B

cfg = dict(enc_in=4, seq_len=12, num_kernels=3, num_class=3, dropout=.1)
core = Classifier(cfg, "lru")
members = [[0, 1, 2], [1, 3]]
net = S27177B(core, members, task="classification", seed=2021).to(device)
# x [B,T,V]，valid [B,T]，labels [B]。优化器在构造 net 之后创建。
net.train()
total, formal, direct = net.objective(x, labels, valid)
total.backward()
# 推理只调用 net.eval() 和 net(x, valid)。
```

- `core` 暴露 `embedding`、`seq` 和任务头。使用原来 128 维、无偏置、same / replicate 的输入卷积。初始化时在 CPU 上构造包装器，再整体移动到目标设备。传入的模块按引用共享，独立纯主干须另行保留相同初值。
- `members` 是固定子图的有序成员表，索引从 0 开始。每组至少两个不同变量，允许跨组重叠。空图直接用 Pure，未覆盖变量保留主路输入。不得按变量数重新排序端口或改变组顺序。
- 分类使用 `core.pool` 与 `core.readout`。整段聚类与重构异常检测使用 `task="reconstruction"` 和 `core.out`。调用 `objective(x, mask, valid)` 时传入未遮盖的 x 和布尔遮挡矩阵 [B,T,V]，内部先将遮挡位置置零。聚类从 `features(x, valid)` 取重构头之前的表示。
- 预测使用 `task="forecast"`，`core.out` 把 128 维映射到变量，`core.time` 沿时间轴从观测段映射到预测段。`objective(x, future, future_mask=mask)` 支持只在实测目标上计分。历史实验使用 96 步输入、96 步输出。
- 三集冻结分类先加载已选纯分类模型，再以 `frozen=True` 包装。原嵌入、主干和任务头设为 eval 且关闭参数更新。训练只优化 `graph`、`outputs` 和 `read_pair`。保留主干对输入的可微计算，不可用 no_grad 包住整个主干。

## 每步计算

设 $i,j$ 为同组的两个不同变量，$g$ 为子图。下列投影均不带偏置，乘号 $\odot$ 表示逐通道乘法。组内所有有向边均参与，包含两个方向，排除自环。

1. **取得当前边。** 逐变量取主路卷积核切片，经共享 128→16 投影并左侧复制填充，按变量做因果卷积。LayerNorm 后投到 5×32 维，依次为值、键、成员保留率、沿用的闲置槽和组保留率的输入。值和键取 tanh，保留率取 sigmoid。成员状态从零开始，$s_{i,t}=a_{i,t}\odot s_{i,t-1}+(1-a_{i,t})\odot v_{i,t}$。本步取证 $E_{ij,t}=s_{i,t-1}\odot k_{j,t}$，原路径 $J_{g,t}$ 为这些边的均值。
2. **提取变化。** $d_{ij,t}=\mathrm{SiLU}(W_t[\Delta E_{ij,t-1},\Delta E_{ij,t}])$，其中 $\Delta E_t=E_t-E_{t-1}$，按旧到新拼接，64→16。对每个端点分别求全部出边、入边的 $d$ 均值，拼接后经 32→32 投影及 SiLU 得到 $p_i$。第一条有效边需要前一时刻的发送状态，因此有连续四个有效时间点后才启用变化项，开头三个位置为零。
3. **先配对，再汇总。** $G_{ij,t}=W_g E_{ij,t}$ 为 32→16，$M_{ij,t}=W_m[d_{ij,t},p_{i,t},p_{j,t}]$ 为 80→16。先在每条边上计算 $G\odot M$，再求边均值，经 16→32 投影得到 $C_{g,t}$。五个新增矩阵在所有时间、边与子图间共享，共 **4,352** 个标量。
4. **沿用 271 的记忆和回写。** 将组内成员的保留率输入取均值后做 sigmoid 得到 $b_{g,t}$。组状态为 $r_{g,t}=b_{g,t}\odot r_{g,t-1}+(1-b_{g,t})\odot(J_{g,t}+C_{g,t})$。无效位置保持旧状态且屏蔽输出。按组做 LayerNorm，按变量归属顺次拼接并投影至 128 维得 $z_i$。令 $u_i$ 为变量单独对原输入卷积的贡献，正式输入为

$$
U' = U+\sum_i [\mathrm{SiLU}(W_t^{read}u_i+W_g^{read}z_i)-\mathrm{SiLU}(W_t^{read}u_i)] .
$$

按变量求和，保留时间轴。加位置编码和 dropout 后才进入原 SSM。图侧读出矩阵起始为零，第一步梯度先到图侧读出，打开后任务误差可以经组状态传回五个新增投影。

## 监督与核对

联合训练使用同一份嵌入、SSM 和头做带图与直通两次前向，复用随机序列和遮挡。基础版损失为 $(4L_{\mathrm{formal}}+4L_{\mathrm{direct}})/9$。分类用交叉熵，连续任务在指定位置用 MSE。没有单独的 M 分类头。选轮和部署只看正式输出。冻结小试仅优化正式输出的交叉熵，直通路对可训练参数的梯度为零。另列的两集辅助监督对照不属于此实现。

`net.graph.mode` 默认为 `"real"`。同权重诊断用 `"off"` 仅置零 C，成员状态与组状态仍在。`"mismatch"` 仅供评估，将本批历史沿样本维循环错配，至少需要两个样本。不能将这两项开关当作独立重训。

这是便于跨机接入的结构参考实现。边张量按组展开，训练保存的中间量随 $B T\sum_g |g|(|g|-1)$ 增长。本机大图运行使用按块执行的专用内核，这里未包含本机 CUDA 加速器、数据、权重和调度器。大图复现需控制显存并保持原逻辑批量、全部成员和有向边。
