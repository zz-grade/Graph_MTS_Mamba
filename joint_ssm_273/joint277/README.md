# 第 277 批 · 两种训练方式的配对小试

训练入口在目录 `joint_ssm_273` 下使用。设计端负责本次 3 集 × 2 骨干的小试，实验端原来的 273 任务照常进行。结果和判据见[交接记录](../SYNC.md)。保留 241 固定子图及顺序、宽度 16/32/128、关闭关系到变量的反馈。无须重算评分或选图。

## 要判断什么

沿用[两种递推与预先判据](../relation277/README.md)。每种训练方式内比较下列两步，并额外报告 independent 相对原版的总变化。

1. 在原保留门上引入当前关系和上一时刻关系的匹配，控制时间步长，写入系数仍等于 1 减保留系数。coupled 相对原版是否提高分类准确率？
2. 将写入系数放开为独立输出。independent 相对 coupled 是否进一步改善分类？观察归一化前的关系状态幅度及实际写入偏差。

各骨干分别看三集方向，另给六个组合的等权描述。若方向一致且增益不集中于一组，优先扩验。反向则降低优先级。差异小时核对实际门值是否分化、分类改判是否抵消，证据不足时保留原判断。三集只用于小试，不满足大范围判据。一次训练中只使用固定的 seed 2021。TEST accuracy used for checkpoint selection。每轮两次 TEST，第一次按准确率减 1e-5 倍批均交叉熵选优，第二次报告，同分覆盖。patience=10，满分停止。选优用过 TEST，结果存在选择偏差。

## 两条训练路径

- 冻结组沿用 271 训练方式。在本次纯骨干选优权重上分别训练 no_feedback、coupled 和 independent。保留 271 的图支路初始化、冻结卷积切片和分块优化。
- 联合组以 273/ref 为直接参照。原版和两版都从相同的骨干初值开始，实时使用可求导的主路卷积切片，保留训练态 dropout。按层初始化的公共部分一致，单个 RAdam 和整体梯度裁剪。新增控制器使用[同一份实现](../relation277/relation.py)，单独固定初值。训练不加载纯模型选优权重。
- 每个组合只训练一次纯模型，每种训练方式各训练三种增强模型，共 42 次。两条路径的初始化、训练阶段和优化方式有差异，跨路径只比较趋势。完整重跑务必将两条路径放在不同目录。

## 运行与核验

按[上层说明](../README.md)配置 CUDA 环境、官方 UEA 文件和环境变量 UEA。两种模式均使用完整的 16 样本批次，末批保留。以下命令在同一工作树运行，实验间不改代码。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
panel=(--data-root "$UEA" --datasets RacketSports NATOPS Handwriting --cores lru mamba2)
python relation277/check277.py
python relation277/train277.py "${panel[@]}" --check
python joint277/train_joint.py "${panel[@]}" --replay --check
python relation277/train277.py "${panel[@]}" --out runs/277/frozen
python joint277/train_joint.py "${panel[@]}" --out runs/277/joint --replay
python audit277/paired.py --data-root "$UEA" --out runs/277
```

联合组的 `--replay` 仅用 CUDA Graph 重放确定性的关系控制器计算，保留梯度。加载、洗牌、dropout、优化、两次 TEST 和选优不在捕获范围。检查覆盖初值相同、非零回写、变化输入、掩码及相对普通运算的前向和梯度，另查图分支能否反传到主卷积。切换 replay 时换输出目录。

[核验脚本](../audit277/paired.py)逐项校验数据与配置、初始化记录、公共轮次的训练顺序、选优轨迹、权重 SHA256 和保存的 logits，输出 paired.json。加 `--partial` 只打印已完成的三元对照。corrected、harmed 是相对参照纠正和新增的错误数，changed 还包括错类之间的切换。控制器的诊断只看同一组最前 16 个 TRAIN 样本，不参与选优。

## 长序列的可选加速

[冻结组加速入口](../replay277/frozen.py) 调用原有训练循环，只重放关系控制器。需要加速时，可将上面的 `relation277/train277.py` 换成 `replay277/frozen.py`。会在冻结组目录额外保存 frozen_execution.json，记录加速代码摘要和各项启用的起始轮次。原训练入口的摘要不含这个外部执行方式，复核时同时检查这份文件。使用下面的命令可从第一轮在临时目录复算同一耦合组，比较已有完整断点，包括权重、训练顺序、优化器、随机数状态和双评估。不要同时向同一个目录运行两套训练。

```bash
python replay277/frozen.py --data-root "$UEA" --out runs/277/frozen \
  --verify-prefix runs/277/frozen/Handwriting/lru/coupled
```
