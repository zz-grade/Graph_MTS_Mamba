# 271-76 基础组 · 图写回和主路直接监督

基于原 271 无反馈关系记忆。**一套嵌入、一个 SSM、一个任务头，训练时调用两次，推理时调用一次。** 新增的是不经过图写回的直接监督。没有第三个辅助读出、额外分类器或输出融合。这里只交付结构，不附实验数据、权重或训练队列。

## 在另一台机器接入

在仓库的 `joint_ssm_273` 下，使用现有 Python 环境运行 `python -m s271_76_base.example`。[示例](example.py) 使用项目的 LRU 和随机张量，检查两路共享、输出形状及梯度，不更新权重。示例引用上级 `model.py`，需要项目已有的 Triton 环境。[模块本身](block.py) 只依赖 PyTorch。

```python
import torch
from s271_76_base import Base271

# core 是已有纯主干。members 沿用本任务的固定成员名单，变量从 0 编号。
net = Base271(core, members, task="classification").to(device)
net.train()
loss, loss_plus, loss_direct = net.objective(x, labels, valid)
loss.backward()  # 只对总损失反传一次，优化器使用 net.parameters()

net.eval()
with torch.no_grad():
    logits = net(x, valid)
```

分类的 `core` 可直接用上级 `model.Classifier` 或 `Extended`。重构使用带 `embedding`、`seq`、`out` 的主干，传 `task="reconstruction"`。`net.objective(x, mask)` 接受完整序列和同形状布尔遮挡，True 位置先置零，两路只在这些位置计算 MSE。需要整段聚类表示时用 `net.features(x)` 取带图的 SSM 输出，沿用外部聚类读出。构造时保留传入的主干参数和可训练标志，基础组按全参数联合训练使用。只把 `net.parameters()` 交给优化器，避免重复注册主干。

## 计算结构

```text
X [B,T,V] ─┬─ 原始卷积 U [B,T,128] ─┬─ U + ΣᵢΔᵢ → 位置编码和 dropout → SSM → 任务头 → L+
           │                         └─ U         → 位置编码和 dropout → SSM → 任务头 → L0
           └─ 每变量卷积 → 成员状态 → 组关系状态 → 各变量读出 → Δᵢ
```

两次前向使用相同观测和相同的 dropout 随机序列。`valid` 是可省略的有效时间掩码 [B,T]，与重构遮挡不同。两路独立计算序列状态，参数共享。正式路径先写回，再进入 SSM。直通路径跳过图分支，保留原始主干的任务损失。

1. **取证**。输入卷积为无偏置的 `Conv1d(V,128,3,padding="same",padding_mode="replicate")`。图路实时取同一卷积按变量的核，投影至 16 维，左侧复制补齐后分组卷积，做 LayerNorm。`fields` 把 16 维映射成五份 32 维，依次用于值、键、变量保持率、保留未启用的反馈槽和组保持率。组保持率先在成员间平均再经 sigmoid。
2. **沿时间保留**。每段序列从零开始。值和键经 tanh，保持率经 sigmoid。对有效时刻，成员状态 $h_{i,t}=a_{i,t}\odot h_{i,t-1}+(1-a_{i,t})\odot v_{i,t}$。组内所有有向异成员对共同形成 $e_{g,t}=\operatorname{mean}_{i\ne j\in g}(h_{i,t-1}\odot k_{j,t})$。组状态 $r_{g,t}=b_{g,t}\odot r_{g,t-1}+(1-b_{g,t})\odot e_{g,t}$。使用上一步成员状态和本步键，首步组证据为零。组状态不反向写入成员状态。即使本步交互相同，过去的组状态不同也可以改变本步读出。
3. **按成员读取**。沿固定子图次序拼接该变量所属组的归一化状态。若 `members=[[0,1,2],[1,3]]`，变量 1 读 64 维，其余各读 32 维。各自用无偏置线性层投影到 128 维，得到 $p_i$。未覆盖变量保留在原卷积中，无图增量。空图使用纯主干。
4. **写回**。$u_i$ 为变量 $i$ 对原主路卷积的贡献。共享矩阵 `read_pair` 的形状为 [128,256]，分成时间半块和图半块。$\Delta_i=\mathrm{SiLU}(W_tu_i+W_gp_i)-\mathrm{SiLU}(W_tu_i)$。每个时间点独立沿变量求和，写入 $U+\sum_i\Delta_i$。SSM 输入仍为 128 维。图半块零初始化，初始两路一致，图半块打开后梯度才能传到上游图参数。
5. **共同监督**。两路调用同一 `core.seq` 和同一任务头。分类沿用 `pool` 加权汇总 `readout`，重构沿用 `out`。总损失固定为 $(4L_+ + 4L_0)/9$，保留原三组比较的分母 9，基础组第三项为零。嵌入、SSM 和任务头收到两项梯度，图路专属参数及回写只收到 $L_+$ 的梯度。推理仅调用 `net(x, valid)`，没有直通结果相加。

结构边界见 [Base271](block.py)。模块复用已有 `core.embedding.value_embedding.tokenConv`、`position_embedding`、`dropout` 和输出宽度为 128 的 `core.seq`。更换主干时保留这些接口，任务不同只替换相应头与任务输入。分类与无标签重构各自使用对应成员表。
