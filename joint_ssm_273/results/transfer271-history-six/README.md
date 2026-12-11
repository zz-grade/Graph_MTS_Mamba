# 六数据集预测和插补 · 271 修正层扩展验证

使用设计提交 [9efc418](https://github.com/zz-grade/Graph_MTS_Mamba/tree/9efc418d529e183405506940fdba0a2b2b513dae/joint_ssm_273/transfer271_input) 的 `write_from_history`。六个数据集为 ETTh1、ETTh2、ETTm1、ETTm2、Weather、Electricity。每个数据集执行五个主干的 96→96 预测和 96 步窗口内的 25% 随机逐点插补，seed 2021，共 60 组。此前完成的 ETTh2 五项预测按同一父权重、代码和评估配置重新核验并复用。

每一组比较同一冻结 Pure 检查点下的旧版 `memory` 和增加 768 个训练参数的新版。各自按验证 MSE 选模，报告 TEST 的 MSE、MAE。相对旧版在验证和测试 MSE 均降低至少 1% 记为改善，均升高至少 1% 记为退化，其余记为未决。Pure 同列用于衡量是否超过纯主干。ETTh2 使用设计清单，其他五集使用已核验的[自建 TRAIN 子图](../../transfer271_input/train_graph_extension_audit.json)。每个已核验组合写入单独的 JSON，包含图和权重指纹、指标及判定。
