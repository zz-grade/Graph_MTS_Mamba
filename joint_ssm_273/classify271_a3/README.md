# A3 与四种回写的 UEA30 分类对照

[图读出与回写](writeback.py) · [分类接入](classifier.py) · [训练](train.py) · [结构检查](check.py) · [配对导出](compare.py)

基于 [4fb41e8 的两层 A](https://github.com/zz-grade/Graph_MTS_Mamba/tree/4fb41e863dd2ce4b002bc102a1ba7e06e1f1bb5c/joint_ssm_273/classify271_ab)。此目录依赖同仓库的 classify271_ab、frozen271、配置和主干实现。A3 为原实验逻辑的独立整理版，原队列继续使用启动时固定的代码，保留各自的源码指纹和输出。四种新变体以 A3 为共同参照。

## 两层读出与残差

```text
X ── 原卷积嵌入 E ──────────────────────── (+) ── 位置编码与 dropout ── 主干 ── 分类头
│                                          ↑
└── 成员特征 v、第一层组记忆 R1             Δ
      └── z1 = P1(v ⊙ R1) ── 第二层组记忆 R2 ── z2 = P2(R2)
             └─────────────────────────────┴── 按下表汇总
```

每层组记忆沿时间递推，第二层组内传播一轮。第一层仍逐成员相乘。第二层保留可训练线性投影 P2，去掉读出时第二次乘 v。同组的 z2 共享，成员差异仍通过 z1 进入第二层。对每个有组归属的变量 i，按原顺序拼接各组的 [z1,z2]，经变量专属线性层和共享图映射得到 128 维 qᵢ。记 Q = Σᵢqᵢ，uᵢ 为该变量的主路卷积贡献经时间投影后的向量。各版均在位置编码前写入 E + Δ。

| 版本与入口参数 | Δ | 变化 |
|---|---|---|
| A3 `a_r2` | Σᵢ[SiLU(uᵢ + qᵢ) − SiLU(uᵢ)] | 沿用 271 逐变量非线性增量 |
| W1 `w1_sum` | Q | 图向量直接求和 |
| W2 `w2_scale` | α ⊙ Q | 每通道学习固定缩放，初值 1 |
| W3 `w3_gate` | sigmoid(WQ + b) ⊙ Q | 由图信号生成随样本和时刻变化的门，偏置初值 0 |
| W4 `w4_split` | α ⊙ Q₁ + β ⊙ Q₂ | 第一层按变量、第二层按组各汇总一次，两个通道缩放初值均为 1 |

W4 的 Q₁ 使用原变量投影的第一层列块和独立图映射。Q₂ 将各组 z2 依次拼接，经分组列块和另一图映射投影。每组只计一次，避免同一第二层读出随组大小重复累加。W4 同时改变参数量和聚合单位，无法单独归因于增量函数。所有新增图映射初始输出为零，初始分类输出应等于对应 Pure。W1–W3 保留原时间映射存储位以对齐初始化，该部分不参与回写。

## 运行与判据

- 完整 UEA30，LRU、Mamba-2、LinOSS-IM、LrcSSM、Mamba-3，种子 2021。Libras 空图，五个 Pure 单列。每版 29 × 5 × 2 = 290 项，四版新增 1,160 项。A3 完整核验后再启动四版。
- Joint 从头联合优化。Frozen 载入同一组 271 Pure 最佳权重，冻结嵌入、主干和分类头，维持 eval，只训练图编码和回写。训练、裁剪、RAdam、batch 和数据处理沿用逐集配置。MotorImagery、PEMS-SF、DuckDuckGeese 微批为 1，按样本比例累加，原 batch 更新一次。
- **TEST accuracy used for checkpoint selection**。每轮两次完整 TEST，第一次最大化准确率减 1e−5 倍批均交叉熵，持平覆盖，连续 10 轮更差或准确率满分停止，第二次报告。测试集参与选模与早停，非独立测试集无偏评估。单种子结果不能代表跨种子稳定性。
- 分模式比较同数据、成员表、初始主干、共同图参数、训练顺序和 Pure 来源的配对。报告准确率差（新版本减 A3，百分点）和胜平负，横向排序取共同完成的交集，未完成项留空。若差异由单一主干驱动，按主干分列。

在 joint_ssm_273 下运行。正式训练由外部调度器绑定单张独占或仅本实验占用的 4090，控制总显存与缓存。以下为单分片示例，需提前设置 UEA、PURE、A3、OUT 及 CUDA_VISIBLE_DEVICES。A3 与 OUT 分目录。不同训练方式使用各自的子目录。CharacterTrajectories 使用与 Pure 一致且通过哈希核验的对齐输入。

```bash
python classify271_a3/check.py
common=(--data-root "$UEA" --datasets all --cores lru mamba2 linoss_im lrc_real mamba3 --shard 0 150)
python classify271_a3/train.py "${common[@]}" --mode joint --out "$A3" --arms a_r2 --check
for arm in w1_sum w2_scale w3_gate w4_split; do
  for mode in joint frozen; do
    extra=()
    if [ "$mode" = frozen ]; then extra=(--pure-root "$PURE"); fi
    args=("${common[@]}" --mode "$mode" --out "$OUT" --arms "$arm" "${extra[@]}")
    python classify271_a3/train.py "${args[@]}" --check && python classify271_a3/train.py "${args[@]}"
  done
done
python classify271_a3/compare.py --a3 "$A3" --out "$OUT" > verified.csv
```

分片编号为 0 到 149。A3 重现实验对两种模式单独使用 `--arms a_r2`，在 TRAIN 检查通过后去掉 `--check`。CPU 合成测试核对读出、零增量、分组投影和梯度。正式训练还要求逐项在 GPU 上做 TRAIN 检查，结束后重新加载最佳权重复核 TEST。仓库不含数据和权重。
