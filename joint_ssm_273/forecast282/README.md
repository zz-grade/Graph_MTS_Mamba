# 第 282 批 · ETTh2 的预测读出小试

原判断见第 274 批的 ETTh2 / Mamba-2。直接回写在 25–48 步退化、73–96 步改善。这里固定 274 的样本、图、成员历史、32 维关系表示和无反馈机制，移除输入端回写。每个目标变量和预测步从原变量读出矩阵及预测头行生成 32 维查询，等权读取所属子图的匹配分。分数对有符号的时间读出权重作指数重标定，保持行绝对值之和及符号。零初始化键投影精确恢复纯模型输出。

两组唯一的计算差别在于关系保持率。evidence 置零以读取当步跨变量证据，成员历史仍递推。memory 使用原学习门累计证据。相同尺寸、参数初始化、数据顺序及 AdamW 协议。比较两组与历史纯模型、274 原图的 MSE、MAE 和四个 24 步区段；累计对当步是主要的机制对照。两版都优于纯模型且相近则保留读取方式；累计额外降低误差才支持在这个案例保留关系历史；两版均退化时停止扩展这个接口。沿用 1% 相对 MSE 作为描述性实践尺度，方向分歧或小差异记为未决。单种子且该案例按已知区段差异选择，不据此声称普遍改善或等效。

在仓库的 joint_ssm_273 目录，按上级 README 准备相同 CUDA 环境和 Mamba-2 依赖。原始 ETTh2.csv 的 SHA-256 见 graphs/ETTh2.json，使用对应的 ETT-small 原始文件。

```bash
export ETT_DATA_DIR=/path/to/csv-directory ETT_RUN_DIR=/path/to/new/forecast282
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m forecast282.run
```

参考成绩和初值、共同轮次训练顺序签名在 reference274.json。只运行两次预测训练，96→96、七变量、seed 2021、batch 128、lr 0.001、weight decay 0.01、clip 4、最多 30 轮，验证集 MSE 选优，持平时保存，patience 10。TEST 在各自选定轮次评估一次。验证集固定 128 个窗口上记录权重与预测变化。输出含原始分段 MSE、全局 MSE/MAE、最佳权重、数值核验及每轮断点。
