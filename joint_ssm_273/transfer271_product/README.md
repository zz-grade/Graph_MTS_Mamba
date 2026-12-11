# 271 乘法修正实验代码

这四个文件对应服务器六数据集预测、插补实验。共用的模型、训练和数据模块取自[加法版快照](https://github.com/zz-grade/Graph_MTS_Mamba/tree/9efc418d529e183405506940fdba0a2b2b513dae/joint_ssm_273/transfer271_input)。扩展数据集的图取自[已核对的 TRAIN 清单](../transfer271_input/train_graph_extension_audit.json)。在独立运行目录将这四个文件与共享模块及图清单放在一起；调度器使用服务器的 GPU 排他检查和已核验的 Pure、memory 基线产物，已完成的加法对照以只读方式参与比较。

`inner_scan.py` 中的 PyTorch 参考和 Triton 实现均使用乘积，反向按乘积法则分别传播给两个输入。正式训练前检查零读出、前向和梯度与参考实现的一致性。[实验结果](../results/transfer271-product-six/)
