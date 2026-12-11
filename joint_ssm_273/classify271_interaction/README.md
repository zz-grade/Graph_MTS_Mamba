# 271 冻结分类 · 完整交互②

在每个子图的 **32 维关系记忆写入处** 加入一个共享的 8 维修正层。父模型为 [271 关闭反馈分类版](../frozen271/README.md)。该配置对应设计端分类小试的 `interaction8`。仓库另有预测与插补的仅乘积版本，见 [transfer271_product](../transfer271_product/README.md)。

## 一次写入如何发生

每个子图在时刻 t 得到原 271 的有向关系观测 o。原保留门 ρ、以下状态与权重都按通道计算。上标 prev 表示同一子图上一时刻的最终状态。⊙ 表示逐元素乘法。

```text
u = (1 − ρ) ⊙ o                            当步写入，32 维
p = ρ ⊙ h_prev + u                         初步关系状态，32 维
e = V RMSNorm(u)                           当前证据，8 维
r = tanh(Q RMSNorm(p))                     从初步状态读出，8 维
h = p + (1 − ρ) ⊙ O tanh(e + r + e ⊙ r)    最终关系状态，32 维
```

本步的 h 进入下一时刻的递推，也经原有 LayerNorm、时间掩码和逐变量读出回写主干。各子图分别保存 h，子图之间共享 V、Q 和 O。三个线性映射均无偏置，共新增 768 个可训练参数。O 零初始化，初始计算回到 271 的累积式。r 同时包含保留下来的历史和本步写入。无效时间步保持状态，对外输出为零。

## 复用与运行

在 Linux CUDA 环境进入 `joint_ssm_273`，按[项目说明](../README.md)准备五种骨干的依赖。模型接口为 `classify271_interaction.model.install(net)`。先用对应纯分类最佳权重构建原 271 冻结模型，安装修正层，再按原 271 构造优化器。

```bash
python -m classify271_interaction.check

python -m classify271_interaction.train --dataset RacketSports --core lru \
  --data-root "$UEA" --pure-dir "$PURE_DIR" --out runs/271-interaction8
```

`PURE_DIR` 指向该数据集、该骨干对应的 `pure/`，需有 `best.pt`、`metrics.json`、`logits.pt`、`history.json`。早期归档另从 `orders/<epoch>.json` 取每轮顺序；支持直接读取已含 order 的 history。逐对确认冻结主干状态与 271 归档相符，然后从头训练图支路及回写层。使用独立输出目录，按原协议恢复本方案的断点。模型和数据由运行端自行准备。

已有本配置的结果时，可以把上面命令的 `--out ...` 换成 `--replay-dir "$OUT/RacketSports/lru/no_feedback"`。入口将复核检查点、测试集样本预测与保存的 logits。回放不更新参数。

## 已完成的分类结果

七集、五个冻结骨干，共 35 个配对。训练 seed 为 2021。每轮双 TEST，第一次按作者分数选优，第二次报告，patience 为 10。RacketSports、NATOPS、FingerMovements 参与选择统一配置，另四集用于确认。表中准确率对数据集等权，差值按未取整值计算。

| 骨干 | 纯主干 | 原 271 | 完整交互② | ② 相对 271（百分点） |
|---|---:|---:|---:|---:|
| LRU | 68.32% | 69.47% | 71.26% | +1.79 |
| Mamba-2 | 75.30% | 75.91% | 76.02% | +0.10 |
| LinOSS-IM | 73.26% | 74.38% | 74.13% | −0.26 |
| LrcSSM | 64.43% | 68.03% | 68.16% | +0.14 |
| Mamba-3 | 74.63% | 75.57% | 75.27% | −0.30 |
| 等权平均 | 71.19% | 72.67% | 72.97% | +0.29 |

相对原 271 为 7 胜、19 平、9 负。三集选参部分的平均差为 −0.04 个百分点，另四集为 +0.54 个百分点。HandMovementDirection × LRU 一项从 25/74 提高至 33/74，其余 34 项的平均差约为 −0.015 个百分点。现有证据支持该配对下有改善，跨主干的稳定增益仍待检验。[35 组正确数、改对改错数及权重摘要](results.json)
