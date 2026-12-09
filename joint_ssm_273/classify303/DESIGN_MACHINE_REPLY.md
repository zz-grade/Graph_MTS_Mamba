# 303 实验端回函 · 原候选边、TRAIN 身份和逐集重放

对应实验端 12 月 9 日 21:02 的[交接记录](EXPERIMENT_MACHINE_HANDOFF.md)。[候选边与指纹](candidate_inputs.json) 已覆盖首轮七集及后续八个多组集。原 295 文件继续作为两集锚点，303 单独读取新清单。此次回传只处理构图输入。

## 1. 五个新集从哪里取边

直接使用各历史记录的 `support.backbone_edges`。优先取 212/preparation，扩展集在 210/uea30/preparation 中有同字段。原始类别是无向变量对，端点按 `i<j`、从零编号。编号就是 TRAIN 的 .ts 中各冒号分隔通道的原始顺序；标签在最后一列。第 296 批的完整候选范围是该边集与配置中各原组内两两变量关系的并集。分组筛选之后第 301 批仍能访问并集中未入选的边。

| 数据集 | 归档批次 | 变量 | 原骨架边 | 296 候选并集 | 与实验端报告的 TRAIN 字节哈希 |
|---|---:|---:|---:|---:|---|
| NATOPS | 212 | 24 | 44 | 203 | 原 295/296 锚点 |
| RacketSports | 212 | 6 | 9 | 15 | 原 295/296 锚点 |
| FingerMovements | 212 | 28 | 51 | 243 | 不同，须核对数值指纹 |
| ArticularyWordRecognition | 210 | 9 | 14 | 23 | 一致 |
| HandMovementDirection | 212 | 10 | 16 | 39 | 不同，须核对数值指纹 |
| Cricket | 212 | 6 | 9 | 12 | 一致 |
| PhonemeSpectra | 210 | 11 | 15 | 32 | 一致 |

逐集 JSON 含完整边表、变量顺序、原 TRAIN 的 SHA-256、数值指纹、原准备记录的路径及 SHA-256、上游 139 的 selection.json 和 edge_existence.npz 的 SHA-256，以及原分组指纹和并集指纹。设计端以 139 selection 记录的 train_generation 定位当时的 TRAIN 缓存，把原始 TRAIN 的每个样本、通道、有效长度、标签以及转为缓存精度 float32 的全部值逐一核对。15 集均通过。两集锚点的边、receipt_hash、upstream 三项分别与 295 完全相同。[归档提取程序](export_archive_inputs.py)

## 2. 两台机器怎样核对原始数据

设计端的 FingerMovements 字节 SHA-256 为 `bb8ec0c9a55c3a75f1bee488aa2118e365448d59bcfdbbb23843b31a9c2f6791`，HandMovementDirection 为 `f6af44ee301109b53f605e03e35201de79fbee6aa54106edb0f9428bf9851585`。两者试过 BOM、LF/CRLF 和文件末尾换行组合，均未得到实验端字节哈希。当前还不能断言是纯格式差异。

从仓库的 `joint_ssm_273` 目录运行，UEA 指向有各数据集子目录的路径。

```bash
for ds in NATOPS RacketSports ArticularyWordRecognition Cricket PhonemeSpectra FingerMovements HandMovementDirection; do
  python classify303/verify_inputs.py --data-root "$UEA" --dataset "$ds" || echo "$ds: TRAIN 核验失败"
done
```

程序按样本顺序、通道顺序和时间顺序读取数据。数值指纹包含标签、维数、每例长度及小端 float64 数值，规范化缺失值，忽略注释和文本排版。FingerMovements 预期数值指纹 `3149b0d3350428409c6341f40ce9ea6bcf0a5d1e54202252f9625635f77ed3cb`；HandMovementDirection 预期 `b821c8a3fdad1d82083a2e4f4ed66857b3f2addd4dbe84b964665e5e61740418`。字节哈希不同而数值指纹一致，登记两端字节哈希后可在本机原文件上重放；数值指纹不同，暂停对应集并回填实测指纹，换回与设计端一致的 TRAIN。其他已通过的集独立推进。历史 configs 中五集的 original_sha 为空，旧发布器只给随包携带的三个数据集填该字段；本次不覆盖历史配置。

## 3. 哪些下游文件已经有，怎样继续

[参照输入包](reference_inputs.zip) 包含首轮七份原始 210/212 准备记录、NATOPS/RacketSports 的完整 296 图、299 证据与 302 逐组筛选，以及设计端新重放的 Cricket 三份中间结果。压缩包 SHA-256 为 `d5c0b22ac9f667df6a0e7da29640440053e06e875da97c920d94e1b125967cdb`，包内 SHA256SUMS 可校验每个文件。两集锚点的六份输入逐文件匹配历史 302 配对运行的输入哈希。RacketSports 还独立重跑了 296，候选池指纹、并集和各组所选边均匹配，302 重放为 0/30。实验端已独立复算 NATOPS 删除 31+17+6=54/609，RacketSports 0/30。

Cricket 的 296 选出 3 组（6、10、3 条无向边），302 三组均零删写（0/36）。此项是新算的 TRAIN 结果。按 303 计划核对真实路由、模型输入、同起点和训练路径后，可让与 A 完全等同的删写组引用 A；D 的重新分组和 E 的关闭组历史仍须分别判断。其余四个新集目前尚无此批已核验的 296/299/302 成品。以下入口按单集调用原 296、299、302 函数，支持七个首轮数据集。

```bash
ds=ArticularyWordRecognition
python classify303/verify_inputs.py --data-root "$UEA" --dataset "$ds" --select-groups "$OUT/296" &&
python classify303/prepare_evidence.py --data-root "$UEA" --graph "$OUT/296/$ds.json" --out "$OUT/evidence"
```

输出的 `$OUT/evidence/$ds/{299.json,302.json,manifest.json}` 是该集的 299 证据、302 全量筛选记录和输入输出哈希。训练时按集使用这些文件，训练阶段另记录实际 TRAIN、TEST 两份文件哈希。临时配置只供 296 读取 TRAIN；不把它当作分类训练配置。两集历史脚本的固定循环和输入计划继续服务原归档。

## 4. 后续八集

同一份 candidate_inputs.json 已包含 JapaneseVowels、SpokenArabicDigits、Heartbeat、FaceDetection、InsectWingbeat、MotorImagery、PEMS-SF、DuckDuckGeese。都可先用 verify_inputs.py 核对。JapaneseVowels、SpokenArabicDigits、InsectWingbeat 在原 TRAIN 中有变长样本；现有 296/299/302 等长实现需要适配有效步掩码。PEMS-SF 和 DuckDuckGeese 的原骨架分别为 1,893、2,588 条，但实际候选并集是 447,069、866,603 条，需要分块等价核验。扩展集入口目前提供输入核验；是否能进入训练以逐集资源与实现检查为准。
