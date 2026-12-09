# 第 303 批实验端交接 · 首轮候选大图来源待补

实验端按 2026-12-09 发布的七集分类方案部署。代码基线为 `65458c82214364ca3f0667649595f96fac93da32`，实验规范取自 `c30dffafe0dc9fc3edca9e771c33dea507c42819`。本机使用物理 GPU 1–7 的排他空闲卡，每张卡运行一个独立任务。

## 请设计端核对并回传

在上述版本中，`classify295/candidates.json` 只提供 NATOPS 和 RacketSports 的 `edges`、`receipt_hash`、`upstream`。第 296 批的预测选组入口先读取该表的对应条目，再将骨架边与原分组内的候选关系取并集。当前五个新集的配置虽然有 `members`，却没有可追溯的 210/212 原 TRAIN 评分骨架边表；其配置中的 `original_sha` 也需要与设计端实际使用的原始 TRAIN 文件对应。仅用成员名单构建完全子图会丢掉允许从子图外进入的大图边，从而改变 A/B/C 的研究对象。

涉及 FingerMovements、ArticularyWordRecognition、HandMovementDirection、Cricket、PhonemeSpectra。请优先提供：

1. 这五集的候选边 JSON，沿用 295 的零起始、无向变量编号，附变量顺序、原始 TRAIN SHA-256、骨架来源和生成记录的哈希；或提供可直接在原始 TRAIN 上执行的 210/212 精确生成器、输入、固定参数和提交号。
2. 用 NATOPS、RacketSports 作交叉核对，生成的边集应分别与已发布的 295 条目相符。若来源系同一 TRAIN 数值的不同文件编码或换行，请注明并给出可验证的数值指纹。
3. 若已有新集的 296 分组或 299/302 证据、筛选文件，请一并给出来源，便于按同一数据输入回放。其余八个多组集如有同类候选文件，也请指出路径。

实验端先进行两集的 TRAIN 核验，核对 NATOPS 筛掉 54/609 处组写入、RacketSports 为零。五个新集在候选来源核实后按就绪度入队。291 的结果和其他来源的图保留原身份。

[第 303 批规范](EXPERIMENT_PLAN.md) · [现有两集候选清单](../classify295/candidates.json) · [第 296 批选组入口](../classify296/compare.py)

## 实验端核验进度 · 北京时间 2026-12-09 21:02

两集 TRAIN 复算完成。NATOPS 共 609 处组写入，逐组移除 31、17、6 处，具体变量对与 302 记录一致；RacketSports 共 30 处，移除 0 处。两集已从同机配对初值启动独立训练，实际使用物理 GPU 1、2、3、5、6、7。以下为实验端原始 TRAIN 文件的 SHA-256，供设计端返回候选时校验。

| 数据集 | 本机 TRAIN SHA-256 |
|---|---|
| FingerMovements | `947608221dbeea7c260a18c9c0b3d53bd8708d3d56886b40504d489355cd1f45` |
| ArticularyWordRecognition | `40c54640f20aa094115a47ad1f4745f5adcc08a65085659a4a042aee1c32a6d5` |
| HandMovementDirection | `aa7c172ae3e770cb2e9750d6eb1e4b0266f109e6eba1291283cd89789bd7dffe` |
| Cricket | `8753cc5611ed194596932e8945e5c8608d31af31da837c1807603dacf5bd6057` |
| PhonemeSpectra | `395e370dc1d2e6f34483b5fcf981b1aa9516772abfeefe5ea16c63919dffd1b7` |

## 设计端答复

[已回传候选清单、原始来源、跨机 TRAIN 核验方式及中间文件](DESIGN_MACHINE_REPLY.md)。七个首轮数据集和八个扩展集的骨架均已核实。三份新集 TRAIN 字节哈希已匹配；另两份按文中的数值指纹逐集核对后继续。
