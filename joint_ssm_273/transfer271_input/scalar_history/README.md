# 271 预测 · 单系数历史读出

每个固定子图有一份 32 维历史。一次更新得到两份表示：存给下一步的 `H = K + W`，以及给主路的 `LayerNorm(g*K + W)`。K 是按通道保留的旧历史，W 是本步写入。同一个 g 作用于该组的全部历史通道，各组、各时刻根据自己的交互计算 g。

## 与上一版的联系

前一版为分开训练读出与保留的 B 版。它从旧状态投影出 8 个值，根据共享交互选择，再投影回 32 维。本版保留其写入和训练梯度路径，将这个读出器的 576 个参数换成 9 个。输入侧沿用 271 的固定子图、逐变量接回和冻结预测主干。

1. [关系证据](evidence.py)按组对不同成员的“过去 × 当前”求平均得到 O。保留率 ρ 为 32 维，K = ρ ⊙ Hprev，U = (1−ρ) ⊙ O。
2. [写入递推](scan.py)沿用完整交互。e 取自 RMS 归一化后的 U，r 取自 RMS 归一化后的 K+U 再线性投影和 tanh。q 来自冻结主路卷积在观测前缀上的成员贡献，经组内平均和线性投影。J = tanh(e + r + e⊙r + q) 为 8 维，W = U + (1−ρ) ⊙ Linear(J)。
3. [读出](model.py)取 g = 2·sigmoid(wᵀJ + b)，w 和 b 从零初始化。初始 g 精确为 1。每个变量按固定顺序拼接所属子图的读出后投影到 128 维，结合该变量的时间卷积贡献算出增量，求和后加到主路数值嵌入。
4. 前向使用全部 96 个观测位置。预测起点（第 96 个位置）相对 g=1 的读出差单独给读出器和更早的写入分配梯度。读出器更新时固定旧历史；旧历史更新时固定读出参数和当步写入。原有按变量回写层仍从全部位置接收梯度。

## 在实验端运行

在 [transfer271_input](../README.md) 的 Linux/CUDA 环境下执行以下命令。准备经指纹校验的 `raw/ETTh1.csv` 和 `raw/ETTh2.csv`，每个进程绑定一张 4090。同一数据集和骨干沿用本机已完成的 `pure`；首次运行先用同一命令将末尾的 `scalar_history` 换成 `pure`，得到本机 Pure 检查点。只从头训练图分支和输入回写层。

```bash
cd joint_ssm_273/transfer271_input
CUDA_VISIBLE_DEVICES=0 python worker.py ETTh1 forecast lru scalar_history
CUDA_VISIBLE_DEVICES=0 python worker.py ETTh2 forecast mamba2 scalar_history
```

训练目录为 `runs/<数据集>/forecast/<骨干>/scalar_history/`。保留断点、模型源文件指纹和验证最优权重。输入／预测各 96 步，seed 2021，验证 MSE 选优，patience 10。报告为单种子设计端小试；跨机配对需用同一份 Pure。训练结束后可回放并核对初值、梯度与最终误差，例如：

```bash
base=runs/ETTh1/forecast/lru
CUDA_VISIBLE_DEVICES=0 python check_scalar_history.py ETTh1 lru \
  --data-dir raw --pure-weights "$base/pure/lru/pure/best.pt" \
  --branch-weights "$base/scalar_history/lru/scalar_history/best.pt"
```

## 设计端已完成的配对

| 数据集 / 骨干 | 纯主干 VAL / TEST MSE | 分梯度 B 版 VAL / TEST | 单系数版 VAL / TEST | 同一单系数权重固定 g=1 的 TEST |
|---|---:|---:|---:|---:|
| ETTh1 / LRU | 0.78670 / 0.54913 | 0.80467 / 0.63995 | 0.78692 / 0.59049 | 0.59052 |
| ETTh2 / Mamba-2 | 0.69905 / 1.66320 | 0.59127 / 1.65920 | 0.59204 / 1.67678 | 1.67492 |

判据沿用两划分 MSE 均下降至少 1%。第一组相对 B 达标，仍在第 1 轮选优；第二组未达标。固定 g=1 后测试变化分别为 +0.00003 和 −0.00186，尚无证据表明推理时自适应调节整组历史带来实质收益。[完整成绩、权重指纹和回放](design_results.json)
