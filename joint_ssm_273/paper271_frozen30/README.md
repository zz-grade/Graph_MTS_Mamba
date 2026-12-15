# 论文主实验补齐 · 原 271 冻结主干分类

2026-12-16 · 实验端接手 · 设计端仅核过归档、清单和离线回收逻辑。此次交接没有在两台机器上代为启动训练。

## 唯一安排

检验在已训练的多变量分类器上，**固定该份完整分类器，只训练原 271 的成员编码、关系递推和逐变量回写**，能否改善同一分类器的准确率。主对照是 Pure 与从这份 Pure 最佳权重接出的 `no_feedback`。维度 16 / 32 / 128。按 30 个 UEA 数据集、5 个时间骨干、种子 2021、0、1、2、42 配对。

此次不排联合训练、完整交互②、读出修正、图滤波、预测或插补。以本节为准，不沿用外层 README 的 273/ref 默认值。冻结范围包含 Pure 的嵌入、时间核和原分类头，整个第二阶段保持 eval。梯度经过固定主干传到图分支。

## 为什么是这些实验

[主表原始快照](../results/triplet271-snapshot-20261209-152511/README.md)保留了 Pure 与 Frozen 两列。另一个[分类归档](../results/classify271-full-interaction-27/)的每条 JSON 同时含 `pure`、`original271` 和 `full`。**只取前两列**，同一对象的 `best_epoch`、`epochs`、`fixed`、`harmed` 和 `full` 属于另一项实验。以数据集、骨干、种子为键比对两版计数和分母，631 个重叠键完全一致，另补 44 个键。不把两份相同记录当两次重复，不将快照计数一致说成权重逐位相同。

| 已发布数据的覆盖 | 已有 | 待核或补齐 |
|---|---:|---:|
| 非空图的 Pure 和原 271 配对 | 702 / 725 | 23 |
| 空图 Libras 的 Pure | 24 / 25 | 1 |
| 全部位置 | 726 / 750 | 24 |

单个种子 2021 已覆盖整套 30 集，150 个位置为 68.4674% → 71.1520%，相对 Pure 为 +2.6846 个百分点，82 胜、49 平、19 负。其中 5 个平局为结构性回退。它是多种子表中的一个切片。四个其余种子按 0、1、2、42 顺序分别缺 5、6、6、7 项。当前为基于 [0d76514](https://github.com/zz-grade/Graph_MTS_Mamba/tree/0d76514d99afd405dc2f76edf63e7cc250d38ba2/joint_ssm_273) 的**已发布记录差集**，实验端磁盘上可能已有可用的后续成果。

## 实验端分工

1. 先核对原多种子任务目录、断点和最新结果，按 [queue.csv](queue.csv) 的 24 个键查找。完整有效的结果直接回收。只缺图阶段时，严格使用同键的原 Pure。缺 Pure 时用原多种子入口恢复或补训 Pure。保留原始文件和旧协议，检查 seed、数据、配置、有序成员、初值、共同轮次 TRAIN 顺序、权重摘要。不能核对的键单独列为未决。
2. EthanolConcentration / Mamba-3 的种子 0、1、2 原快照标为“回写数值核验失败”。查看原日志，定位 Pure、冻结阶段还是已取消的其他组。若前两者已合格则回收，记录原因。若本组核验失败须定位后按原容差复验，不放宽数值检查，不用失败计数入表。种子 42 另查。Libras / Mamba-3 / 42 只核或补 Pure。InsectWingbeat 有 19 项，**已有的 LRU / 0 和五个 2021 均不重跑**。
3. 7 个逻辑队列按 `lane` 0–6 划分，同一键归一个队列。先核查，其他卡不为单项异常等待。`audit_first` 先查失败原因，`pure_only` 只补纯主干，`check_or_complete` 先查后补。每次回收后重新生成剩余表，已有键不再投递。记录实际代码版本及运行环境，进度写入 SYNC 的实验端任务区。不要提交权重、数据或个人路径。
4. 逐项沿用生成原五种子快照的实验端程序。仓库里的 [frozen271/train.py](../frozen271/train.py#L43-L59) 和 [model271.py](../frozen271/model271.py#L176-L199) 是 **2021 归档实现**，初始化、图初值和首轮顺序有固定校验。不可只换目录名或修改 seed 字段。若原多种子入口找不到，请上报原运行命令和可用的清单，单列未决项，不混入重建协议。

## 何处用图

[有序成员](../configs/)与 [271 对应实现](../frozen271/README.md)保持一致。第 241 批保留的中心用于确定成员，实际的 `incidence` 记录归属。组内每步计算全部异成员有向乘积的均值，用逐通道保留门更新每组一份 32 维状态。变量按自己的归属槽读取各组状态，生成修正量加到 128 维输入嵌入，原骨干与分类头作出预测。`no_feedback` 只关掉组状态对成员递推的反馈。既保留了旧组状态，也保留了图到主干的回写。零回写时输入应还原 Pure。唯一空图退回 Pure，保留在全表，另报非空图分母。

按原配置分别优化状态编码与读出两组参数。每轮两次 TEST，首次以准确率比例减 1e−5 乘批均交叉熵的算术均值选优，同分覆盖，连续 10 轮更低或满分停止，第二次报告。日志保留 `TEST accuracy used for checkpoint selection`。TEST 参与选模，报告探索性比较。

## 清单和回收工具

在 `joint_ssm_273` 下运行。仅需 Python 3.9+ 标准库，不触发训练。输出目录须为新目录。

```bash
python paper271_frozen30/test_plan.py -v
python paper271_frozen30/plan.py --out runs/paper271-audit-01
python paper271_frozen30/plan.py --receipts verified.json --out runs/paper271-audit-02
```

前两条核对已发布记录和分卡表。第三条在实验端核完实际 checkpoint 后使用。`verified.json` 是本次新增的累计 JSON 数组，按 [plan.py 的 receipt](plan.py) 提交。工具检查配对键、协议标志、计数与分母、原始配置及成员表摘要，还会拒收跨键复用已知 checkpoint 文件的记录。代码、实际运行配置、数据、初值及训练顺序摘要只校验格式，真实内容与所选权重需在实验端核验。

| 字段 | 来源和含义 |
|---|---|
| `dataset, core, seed, n, members_sha, scope` | 按队列表。`seed,n` 为整数。`base_config_sha256` 取 ledger 的存档配置摘要，摘要算法同 helpers.digest。 |
| `code_sha256, config_sha256, data_sha256, init_sha256, train_order_sha256` | 实际代码集合、运行配置、预处理数据清单、纯主干初值和训练顺序记录的 SHA-256，小写十六进制。记录实际种子。 |
| `selection, verified, pure, pure_sha` | `author_double_test_patience10`，仅在原档核验通过后设 true，Pure 的 {correct,n,accuracy} 和 best.pt 文件 SHA-256。accuracy 用 0 至 1 的比例。 |
| 空图 | `arm` 为 `pure`，不填图结果或图文件摘要。 |
| 非空图 | `arm` 为 `no_feedback`，`dims` 为 [16,32,128]，`original271` 同 Pure 计数字段，`original_sha` 是图文件摘要，另填 `graph_init_sha256`。 |
| 非空图的冻结证据 | `pure_state, baseline, final_frozen_state` 分别取 Pure 所选权重的状态摘要、挂接前和完成后冻结参数的状态摘要，三者相等。状态摘要与 .pt 文件散列分开核对。`zero_replay, common_order` 两项按实际检查填 true。 |
| 原数值异常 | `resolution` 提供原故障阶段、日志索引和处理结果。 |

`ledger.csv` 保留原快照状态、来源、分母和空图空值。全部新回执连同异常处理经过保存为 `accepted_receipts.json`，可按清单里的摘要回查。`queue.csv` 与 `lane-0.csv` 至 `lane-6.csv` 是残余任务。`report.json` 只汇总完整的种子，750 个位置齐后才给全体均值、分骨干、分数据集和 725 个非空图的结果。测试中的合成回执只在内存中验证程序分支。

## 回答论文问题的边界

逐组算 100 × (原 271 正确数 − Pure 正确数) / TEST 样本数，先在同数据集上对骨干和种子取平均，再对 30 集等权平均。全表完整时这与按 750 项等权一致。正向结果支持冻结后适配的整体收益。主干间方向分化则报告适用范围。接近零或为负时保留原表，不更换种子、规则或子集。

完整分支相对 Pure 包含额外训练机会。已有[同轮数 Pure-2](../results/triplet271-snapshot-20261209-152511/pure2.md)只在其 143 个共同配对上比较。第 279 批把保留率置零，也改变本次写入强度。两者都不能把全部提升归因于长期组历史。本次没有追加这些实验。
