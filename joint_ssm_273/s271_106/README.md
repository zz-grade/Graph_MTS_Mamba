# 271-106 · 独立保存有向关系，按同一接收者协同读取

2026-12-28 · [通用结构](block.py) · [105 的独立状态](s271_105.py) · [102 的地址参照](s271_102.py) · [批量重构](packed106.py) · [最小示例](example.py) · [核对用例](test_s271_106.py)

## 拉取与自检

本分支包含完整依赖。已经在分支上的用户可直接进入 `joint_ssm_273`。首次获取可在一个新目录中执行以下命令。环境使用 Python 3.10 以上和 PyTorch，完整测试另需 pytest。设计端使用 PyTorch 2.7.1。

~~~bash
git clone --single-branch --branch codex/s271-106 https://github.com/zz-grade/Graph_MTS_Mamba.git Graph_MTS_Mamba_106
cd Graph_MTS_Mamba_106/joint_ssm_273
python -B -m s271_106.example
python -B -m pytest -p no:cacheprovider -q s271_106
~~~

也可在仓库根目录执行 `python -B -m joint_ssm_273.s271_106.example`。以上只用合成输入，未加载真实样本或训练权重，未进行优化器更新。原 91 入口和实验队列不变。

## 接到同一个 SSM

在 CPU 上先构造各组独立的同起点主干，再构造包装模块，最后移动设备并创建优化器。已有 core 需提供 [91 的接口](../s271_91/README.md)。成员名单用原变量下标，每组至少两个成员。未入组变量仍走主路。

~~~python
from copy import deepcopy
from s271_106 import S271105, S271106, T24, Packed106

groups = [[0, 1, 2], [1, 2, 4]]  # 五变量示例，真实实验传原来的固定子图
parent = S271105(deepcopy(core), groups, task="classification", seed=2021)
direct = S271106(deepcopy(core), groups, task="classification", read_mode="direct", seed=2021)
model = S271106(deepcopy(core), groups, task="classification", read_mode="gnn", seed=2021)
logits = model(x, valid)
total, formal, bypass = model.objective(x, labels, valid)
~~~

- `x` 的形状为 [批量, 时间, 变量]，`valid` 为 [批量, 时间] 的有效步标记。分类需要 core.embedding、core.seq、core.pool 和 core.readout，嵌入宽度 128。
- `task="reconstruction"` 时提供 core.out，目标是与 x 同形状的布尔遮挡张量。`task="forecast"` 另需 core.time，目标为 [批量, 预测步数, 变量]。直接调用普通构造器默认联合训练。
- `T24(core, members, k, read_mode="gnn")` 沿用原双遮挡聚类协议，固定 SSM 与重建头，嵌入可训练，第二视图只读原高层组状态。对照使用 `read_mode="direct"`。
- `Packed106(core, members, read_mode="gnn")` 为原批量重构接口，固定嵌入、主干与重建头，至少 7 个入组成员。`reference=True` 可切到逐成员计算。少于 7 个入组成员时使用通用结构。冻结端口只交付代码，不自动启动实验。
- `learn_time=True` 沿用 105 的可学习保留偏置。固定为 False 后偏置为零，动态写门仍然存在。不同结构、读取方式、时间开关和图布局的检查点不可混装。复现实验时另记固定成员、初始化、训练协议及种子。

## 读取时改变什么

当 B 的当前状态和 A→B 的当前交互接近时，C→B 过去如何配合，可能改变 A 的旧记录对 B 的用途。由原任务误差通过 SSM、成员增量、浅层历史输出和读取权重反向训练查询、消息与早期写入。无额外标签或损失。

|对照|读取方式|用途|
|---|---|---|
|271-105|四个共享地址|原结构参照|
|271-106 direct|原分数直接加权各条边的旧状态|考察去掉地址混合的影响|
|271-106 gnn（默认）|一层 GNN 先调节各边的分数，再直接读取|相对 direct 考察协同读取的额外作用|

1. 同一接收者所属子图中各来源取并集，重复边去重，两个方向分开。每条有向边保存自己的 8 维历史，沿用 105 的候选投影、写门和每条边的时间偏置。本步先读旧状态，当前写入在以后才可读。
2. 将一条入边视为一个节点。A→B 的邻居是指向 B 的其他入边，如 C→B 和 D→B。将当前 32 维交互与这条边的旧状态拼为 40 维，分别投影为 8 维查询 q 和消息 m。额外打分为 q 与其他入边消息均值的内积除以 √8。只有一条入边时增量为零。实现先按接收者求和，再减去自身，无需构造边数平方的矩阵。
3. 额外打分加到原查询分数，保留分数为零的空读项，归一化后直接汇总旧状态。邻边消息不写回独立历史。高层组更新、分层门、当步来源投影、逐成员增量求和与每个有效步回写均不变。SSM 仍可保存这些读数带来的影响。
4. 两个 106 版本都移除 105 的两张角色参数表。gnn 相对 direct 增加 640 个共享参数。每样本浅层持续状态为 8E 个标量，E 为去重后的有向对数。历史输出初始为零，先由它接收梯度。它离开零后，任务反馈才会沿此路径训练 GNN 和早先写入。

## 验证范围

交接版的 53 项合成检查覆盖 102、105 和 106。固定所有当步输入，改变 C→B 的旧记录，GNN 能通过读取权重改变 A→B 的贡献。保持写入相同，上一时刻的读取消息不会串入下一次浅层状态。单搭档、填充、重叠子图、批量和逐成员梯度、检查点隔离及各任务接口均有对应测试。

[check106.py](check106.py) 和 [check105.py](check105.py) 是可选的五套布局检查。它们另需已有实验目录下的 `experiment_archive/271_reconstruction_ad/<数据集>/design.json`，使用 `--root` 指定该目录树的根。日常自检无需这些文件。此提交不含数据、权重或任务成绩。只有在相同训练条件下依次比较 105、direct 和 gnn，才能判断去掉共享地址与协同读取各自是否有任务收益。本次不排训练。
