# 271 修正层逐元素乘法对照

从[加法版](https://github.com/zz-grade/Graph_MTS_Mamba/tree/9efc418d529e183405506940fdba0a2b2b513dae/joint_ssm_273/transfer271_input)修改修正层内部的交互。在每步中先计算暂存记忆 P，再将 8 维当步证据 a 和从 P 得到的 8 维历史读出 b 逐元素相乘。修正为 O·tanh(a ⊙ b)，外层仍用 R = P + (1−ρ)·修正。原始嵌入、主干、任务头冻结，图分支从同一初值训练。

测试六个数据集 × 五个主干 × 预测与插补，共 60 个配对，seed 2021。各组合加载同一 Pure 权重并沿用[对应的 TRAIN 图](../../transfer271_input/train_graph_extension_audit.json)。每次用验证 MSE 选模，最终报告验证和测试 MSE/MAE。逐组 JSON 中，pure、old、new 分别代表纯模型、原累计记忆、逐元素乘法修正。另在有已完成加法版的组合中提供 additive 字段和相对加法版的误差变化。每组检验专用扫描的前向与五个输入的反向梯度，以及屏蔽历史读出时新增修正归零。
