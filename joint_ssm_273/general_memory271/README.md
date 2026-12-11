# 271 通用关系记忆

分类、预测、插补共用 `RelationMemory` 的变量历史、组记忆、逐时读出和输入侧回写。每次训练传入该任务的原生骨干和任务头。三项任务复用同一结构，可分别训练各自的权重。该入口按照传入参数的 `requires_grad` 训练，新建骨干默认参与联合训练。

## 关系如何保存和使用

固定组取自该数据集的训练集构图清单。每个成员由主干输入卷积对应的权重切片因果编码到 16 维。每组计算不同成员之间“过去状态 × 当前键”的逐维乘积均值，形成 32 维关系证据。用组内求和并扣除自配对即可得到同一结果。各组共享更新参数，各自维护一份历史。

对组内每个时刻，记衰减后的旧历史为 K，当前证据经写入率缩放后为 U。用 U 的投影 e、临时状态 K+U 的投影 r 和主路在当前前缀上的组内查询 q 形成 8 维交互 J = tanh(e + r + e⊙r + q)。J 同时产生写入修正和历史读出系数 g = 2σ(wJ+b)。新写入为 W = U + (1−ρ)·revision(J)。存入下一步的状态为 H = K + W，本步供主路使用的信号为 LayerNorm(gK + W)。这样同一份历史本次可被弱读，下一步仍可以取出。

每个变量按清单顺序取回所属组的读出，拼接后投影到主路的嵌入宽度。联合读出相对只读时间特征产生的增量，经变量求和加在原始卷积输出上，再接位置嵌入和主干。回写权重零初始化，初始输出与相同输入、相同骨干的 Pure 一致。无组时直接调用原嵌入。

与归档的预测单系数版相比，通用版保留同一套前向记忆方程，开放每个有效时刻的任务梯度。三项任务都有机会从实际损失学习记忆的保存和使用。原预测版冻结 Pure，并把新增读出的梯度集中在观测窗口末尾，两版的成绩需分别报告。

## 调用

从 `joint_ssm_273` 导入，传入原生模型（有 `embedding`、`seq` 及任务头）、零起始变量编号的有序子图清单和任务名。用同一份清单恢复检查点，载入时会核验组顺序。如果已有模型封装在 `pure.native`，传入其中的 `native`。

```python
from general_memory271 import RelationMemory

net = RelationMemory(native_classifier, groups, "classify").to(device)
logits = net(x, valid)                       # [B, classes]，valid 为 [B,T]

net = RelationMemory(native_forecaster, groups, "forecast").to(device)
prediction = net(history)                    # [B, horizon, V]，仅传入已知历史

net = RelationMemory(native_imputer, groups, "impute").to(device)
observed = raw.isfinite() & ~held_out & valid[..., None].bool()
estimate = net(raw, valid, observed=observed) # [B,T,V]
target_mask = held_out & raw.isfinite() & valid[..., None].bool()
loss = (estimate[target_mask] - raw[target_mask]).square().mean()
```

分类复用原 `pool/readout`；预测复用原 `out/time`，预测长度由原任务头决定；插补复用 `out`。预测的窗口目标仅用于计算外部损失。插补的 `observed=True` 表示可见，应在原始缺失被填零之前生成。遮挡值在两条通路进入卷积前清零，当前不可见成员不能提供当前键。过去已观察的成员可提供历史。整组无当前可写证据时保留原状态，有效的缺失时刻仍可读取历史。填充位置的关系读出为零。

## 复核

在仓库现有的 PyTorch / Triton 环境下运行以下命令。模型本身使用 PyTorch，检查程序调用仓库归档的真实 LRU 分类及回归实现。

```bash
cd joint_ssm_273
python -m general_memory271.check --device cuda
```

设计端已在 CUDA 用合成输入核对三个任务的输出形状、零回写与空组同 Pure 逐元素一致、一步优化后真实任务损失向主干和读写层反传、中间时刻读出可回传到过去。插补还检查了隐藏值替换不影响输出、隐藏输入梯度为零、可见真零仍有梯度。这些检查覆盖结构与数据流。真实数据的准确率、MSE、相对 Pure 的增益以及长序列吞吐尚待测量。
