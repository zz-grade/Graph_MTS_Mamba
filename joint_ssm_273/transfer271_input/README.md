# 第 271 批输入嵌入图分支的预测与插补迁移

[单系数历史读出预测版](scalar_history/README.md)提供 `scalar_history` 训练入口、已完成的两组本地配对及同权重回放。

本目录保存 2026-12-10 在实验服务器生成预测与插补结果时使用的代码和配置。预测沿用第 286 批的任务流程，插补沿用第 287 批的任务流程。两个任务共用第 271 批的逐变量输入嵌入写回。对应结果见[逐组记录和误差诊断](../results/transfer271-input-20261210)。

## 模型和训练顺序

1. `pure` 从头训练数据集、任务、主干各自的基线。输入先经过数值和位置嵌入，再经过序列主干和回归头。预测头逐步投影变量后沿时间轴做线性映射，插补头在每个时间点直接重建变量。
2. `instant` 和 `memory` 都加载同一组 Pure 的最佳验证权重。第二阶段冻结原始嵌入、序列主干和任务头，只训练图编码器及读出参数。冻结的嵌入保持评估模式；训练循环给 Pure 使用的外部 dropout 掩码在这两个图版本的 forward 中不使用。
3. 图分支从输入读取固定 TRAIN 子图的成员。每个变量通过因果卷积形成局部特征，组内用历史变量状态和当前其他成员的键计算关系观测，每组有 32 维关系信号。`instant` 读取本步加权关系观测，保留形成观测所需的变量历史。`memory` 额外保留组关系历史，按通道学习保留系数并累积更新。两种方案均关闭组关系到变量状态的反馈。
4. 每个变量收集它所属各组的信号，按固定组顺序拼接和投影。共享读出计算加入图信息前后 SiLU 输出的差，将各变量的差值加回原始数值嵌入，再加位置嵌入、送入原主干。图读出权重对应的图输入块从零初始化。训练入口在更新前检查与 Pure 的输出逐元素相等，并通过修改读出验证变化从第一个主干块的输入传入。

## 任务和配置

| 项目 | 本次运行 |
|---|---|
| 主干 | LRU、Mamba-2、Mamba-3、LinOSS-IM、实值 LrcSSM |
| 预测 | 输入 96 步，预测未来 96 步 |
| 插补 | 96 步窗口，随机遮挡 25% 的位置，只对隐藏位置计算误差。训练逐轮重抽，验证和测试使用固定遮挡 |
| 优化 | seed 2021，AdamW，学习率 0.001，权重衰减 0.01，梯度范数上限 4，batch 128，微批 24 |
| 选模 | 最多 30 轮，验证 MSE 持平或改善时保存，patience 10；所选权重在 TEST 计算 MSE 和 MAE |
| 数据 | ETTh2、ETTh1、ETTm1、ETTm2、Weather、Electricity。数据指纹见 [protocol.json](protocol.json) |

## 文件入口

- [worker.py](worker.py) 负责数据身份核验、Pure 实现和任务分派。参数依次是数据集、任务（`forecast` 或 `impute`）、主干、方案（`pure`、`instant` 或 `memory`）。
- [input271.py](input271.py) 是本次迁移适配器，包含当步关系、回归头接入、冻结训练、写回和梯度核验。
- [src/frozen271/model271.py](src/frozen271/model271.py) 定义第 271 批关系状态、逐变量读出和写回；[src/relational_scan_266.py](src/relational_scan_266.py) 实现关系扫描。
- [预测循环](src/forecast286/run.py)、[插补循环](src/impute287/run.py) 和[扩展维度插补](src/impute_ext.py) 记录实际评估实现。模型方案由 worker 分派。
- ETTh2 使用[设计端原清单](src/forecast282/graphs/ETTh2.json)。ETTh1、ETTm1、ETTm2、Weather、Electricity 使用 `train-corr-full-support-v1` 自建 TRAIN 图。该扩展在双近邻完整骨架上传播；在 ETTh2 核对了分数、骨架、中心、变量分组和最终有序成员。Weather 排除一个单变量组。见[生成脚本](build_train_graphs.py)和[逐集清单指纹](train_graph_extension_audit.json)。
- 运行依赖项目的 Linux/CUDA 环境、与骨干匹配的 Mamba 实现和已通过指纹核验的 `raw/<数据集>.csv`。环境准备参见[主项目](../README.md)。应通过项目 GPU 排他调度绑定单张卡，先完成同一组合的 Pure，再执行两个图方案。

对应 ETTh2 图分支训练记录的 SHA-256 为 `0d7eaf63d6f3f7e30b33e20dc3a728c5e04dcd98d261e273ee046577ba3bcba0`（适配器）和 `f1c8a79a08b0d7b980ad26c4a8e411653f6c096b827a05252895813e646d7eb4`（第 271 批模块）。
