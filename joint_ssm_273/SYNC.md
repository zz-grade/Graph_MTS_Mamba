# 结构与实验交接记录

两台机器以本文件为准。当前推荐起点为 **273 / ref，16/32/128，从头联合训练，关闭关系到变量的反馈**。使用方法见 [README](README.md)。本文件不触发训练。

## 结构验证的训练口径

分类、预测和插补的结构验证默认从头联合训练，主干、关系分支和任务读出中的可训练参数一同更新。只有用户针对该次实验明确同意冻结的模块和用途后，才可安排冻结参数的训练对照，或采用冻结训练的成绩作为结构验证依据。已训练权重上的开关回放单列为推理诊断；结构收益使用匹配训练条件的配对成绩。

## 论文研究主线 · 显式子图组织多变量 SSM 的关系记忆

显式子图规定哪些变量的交互历史被共同记忆，SSM 从数据中学习这些关系如何写入、保留和读出。论文要回答的核心问题是：模型看到相同的当前关系时，单独保留这组关系的形成和演变历史，能为任务额外提供什么信息？

后续结构设计、消融和跨任务迁移都对应这一问题。分类关注关系的演变能否区分样本，预测关注截至当前的关系历史能否解释未来变化，插补关注可观测关系的历史能否帮助恢复缺失值。不同骨干和任务可以采用不同读出方式。分别记录整体结构的增益、关系历史本身的增量及已验证的任务范围。

2026-12-09 确认此主线。现有分类消融显示，关闭关系累积后仍保留部分收益。预测第 283 批在 ETTh2 上的真实配对比打乱配对降低 4.58% 的测试 MSE；这项对照同时改变当步关系和跨时配对，关系记忆的独立贡献仍待验证。跨骨干、跨任务的普遍性是研究问题。

## 287 设计端 · 五骨干 ETTh2 插补

第 286 批的并联关系记忆已完成 15 次插补训练，96 步窗口、25% 随机逐点遮挡、seed 2021。历史版相对纯版按验证和 TEST MSE 均改善至少 1% 的判据，0 组改善、3 组退化、2 组未决。相对同容量当步版，Mamba-2 两划分分别降低 1.30% 和 2.62%，仍落后其纯版。Mamba-3 只写当步关系相对纯版两划分均改善超过 1%。同权重验证回放中，五组中的四组保留完整回写优于关闭回写，直接回写的作用与预测试验存在差异。单数据集、单缺失机制，实验端无需重复排队。[完整结果](impute287/results.md) · [运行说明](impute287/README.md)

## 286 设计端 · 完整骨干并联子图关系记忆 · ETTh2 预测

完成五骨干、两种图版本共十次联合训练，复用已核验的第 285 批同微批纯基线。固定三个 TRAIN 子图。两种图版本唯一的差别是是否累积子图历史。按验证和 TEST MSE 均改善至少 1% 的预设判据，完整历史版相对纯模型仅 Mamba-3 达标，LRU 两划分方向相反，另三种骨干退化。历史版相对同容量当步版，五个骨干均未达到改善判据；Mamba-3 的 TEST 额外降幅为 0.59%。本结果限于 ETTh2、96→96、seed 2021。实验端无需重复排队。[逐骨干结果与消融](forecast286/results.md) · [实现和运行协议](forecast286/README.md)

同权重验证回放（2,785 个窗口）：相对完全关闭回写，开启完整回写使 Mamba-2、Mamba-3、LRU、LinOSS-IM 的验证 MSE 增加，实值 LrcSSM 降低。五种骨干的完整历史回写均比只回写当步关系的验证 MSE 高。该诊断定位训练后读出路径的直接影响。训练期路径的影响和测试期泛化仍需分别解释。[回放记录](forecast286/validation_readout_replay.json) · [回放代码](forecast286/diagnose_read.py)

## 285 设计端 · 五种骨干 ETTh2 预测配对 · 2026-12-09

沿用 283 的组内关系观测，把 3/8 原生状态分给三个固定子图。ETTh2、96→96、seed 2021，同初值、同微批的 TEST MSE 降幅分别为 Mamba-2 +5.19%、Mamba-3 −60.41%、LRU −3.62%、LinOSS-IM −5.11%、实值 LrcSSM −43.46%。验证 MSE 同向。历史 Mamba-2 纯版整批反传，1.8151 对 1.5770 的 13.12% 单列；本轮纯版同微批重训为 1.6632。完成九次新训练，实验端无需重复。271 与 283 已共用当步关系观测，记忆位置、写入与读出仍不同。后续跨任务选型用同一实现分别对照任务基线，跨任务机制增益仍待检验，候选方案尚未派发。[完整配对与结构对应](forecast285/results.md) · [运行说明](forecast285/README.md) · [同微批复核](forecast285/microbatch.md)

## 284 设计端 · ETTh2 关系记忆的保留方式 · 2026-12-09

同一 5＋3 结构从相同公共权重联合训练。283 原生、每步清空、固定半衰期、平滑遗忘的验证 MSE 为 0.5414 / 0.5813 / 0.6160 / 0.5550，TEST 为 1.5770 / 2.1530 / 1.8878 / 2.0211。原生相对清空版验证低 6.86%、测试低 26.75%；两种新保留方式均未超过 283。事后只用验证集，在原生版最佳权重上当场清空，MSE 从 0.5414 降至 0.5259，固定和平滑版也同向。保留“训练时允许关系状态累积”的结果，推理时历史读出直接改善预测仍为未决。单集单种子，小试结束。[结构、判据与代码](forecast284/README.md) · [结果与验证回放](forecast284/results.md)

## 283 设计端 · 图约束的 Mamba-2 状态头 · 2026-12-09

ETTh2、96→96、seed 2021。在原八头中以五个自由头和三个固定子图头重新组织状态，增加对 1/24h 单变量参照残差的训练监督，两次联合训练均已完成。纯模型 / 打乱配对 / 真实配对的 TEST MSE 为 1.8151 / 1.6528 / 1.5770；真实比打乱低 4.58%，四个预测段均改善，验证方向相同。打乱也比纯模型低 8.95%。真实在 +24h 辅助预测上相对打乱仅改善 0.67%，验证上反而变差。保留整体预测表现，关系状态学到额外可预测信息的机制尚未由辅助任务证实。打乱对照逐目标保留自身历史；其余成员取更早且不重叠的 TRAIN 供体，改动也涉及工况匹配。实验端无新增队列。[运行入口与预设判据](forecast283/README.md) · [逐段及辅助结果](forecast283/results.md)

## 282 设计端 · ETTh2 预测读出 · 2026-12-09

第 274 批直接迁移在 11/12 组暂停，第 275 批未启动。本次仅运行 ETTh2 × Mamba-2 的 96→96 预测。固定 274 子图、主干起点和数据，比较当步关系证据与累计关系记忆对预测头按目标变量和未来步的调节。两次联合训练均完成。纯、274 早期回写、当步证据、累计记忆的 TEST MSE 分别为 1.8151、1.8218、2.4670、2.3894。累计比当步低 3.15%，验证集排序反向，两版均落后于纯模型。按预案停止扩展这一读出接口；实验端无新增队列。[代码与运行说明](forecast282/README.md) · [分段结果与读出核验](forecast282/results.md)

### 282 预测读出的误差来源 · 事后回放

在原最佳权重上，仅重放全部 TRAIN、VAL 窗口。累计版的 TRAIN MSE 从关闭调节的 0.2358 降至开启后的 0.2170，单独训练的纯模型为 0.2162；VAL 从 0.6999 升至 0.7076，纯模型为 0.6630。当步版同向。累计版验证误差差额 0.0446 中，关闭调节后仍有 0.0370。此为同一权重的输出分解，不能确定训练动力学原因，也不能直接分解 TEST 差额。272 冻结版的 ETTh2 五个骨干也出现 TRAIN 改善、VAL 退化。暂不扩展这个预测接口。实验端无新增任务。[逐变量及总体分解](forecast282/train_val_readout_diagnosis.json) · [回放代码](forecast282/diagnose_readout.py)（从 joint_ssm_273 用 python -m forecast282.diagnose_readout，另设 ETT_PURE_CHECKPOINT 指向原 274 纯模型最佳权重）。

### 282 固定平均读法 · 事后回放

按目标变量、未来步和历史位置在 8,449 个 TRAIN 窗口上平均最终读出权重，在 2,785 个验证窗口分别替换同一份权重的读法。关闭 / 固定 / 动态的验证 MSE，当步证据为 0.69245 / 0.69225 / 0.69489，累计关系记忆为 0.69995 / 0.69925 / 0.70761。两版固定读法相比关闭分别仅改善 0.03% / 0.10%，未达到原 1% 实践尺度。TRAIN 各窗口调节幅度平均 19.45% / 20.52%，跨窗口有符号平均后为 0.59% / 0.67%。两版在第 1–24 步动态读法的 MSE 均低于固定，后面三段均较高。结果支持本例的动态改动在长预测步平均有害；未找到足以独立提高精度的全局平均改动。同一稳定规律也可能随工况而异。未重新训练或评估 TEST，无新增训练安排。[数据与逐段指标](forecast282/fixed_mean_replay.json) · [回放代码](forecast282/fixed_mean_replay.py)

## 281 设计端小试 · 已有增益的三个配对 · 2026-12-09

依据 279/280 的配对结论，核验逐变量历史、跨变量历史乘积及给定预算下原成员分组的增量。仅纳入 RacketSports / LrcSSM（历史净增 20/152）、NATOPS / LrcSSM（4/180）、PhonemeSpectra / LinOSS（123/3353）。比较逐变量回写、原组内自身乘积和异变量乘积。后两集另做两次固定匹配置换、100% 全局参照及 50% / 25% / 10% 有向对预算。沿用冻结纯模型、同一起点、双 TEST 选优，分别报告改判、配对区间和实测资源。只解释这三个已获益案例。设计端运行，280 其余组合保持暂停，实验端不重复派发。[预定判据与代码](mechanism281/README.md)

### 281 设计端结果

[逐项准确率、预算、改判和区间](mechanism281/results.md)。33/33 项已核验，含 27 次新训练、6 次复用权重回放。RacketSports、NATOPS、PhonemeSpectra 三个配对，逐变量历史相对纯模型分别增加 12.50、2.78、2.42 个百分点。原图异变量乘积相对逐变量分别多 1、少 1、多 42 个正确；固定分组只替换自身与异变量乘积时，原版分别多 4、少 1、多 33 个。保留逐变量历史作为主要参照，PhonemeSpectra 的交互增量值得保留为待验证线索。

完整原图相对两份匹配置换的平均，NATOPS 为 +0.56、PhonemeSpectra 为 +0.64 个百分点，配对样本区间均跨零。固定相同有向对预算后，两集在 50% / 25% / 10% 三档分别为 −0.83 / 0.00 / −0.56 和 −0.09 / −0.10 / −0.09。该结果不支持现有分组在有限交互下更善于保留判别关系；稀疏档是在组内固定均匀裁边，带边分的排序策略另属其他问题。RacketSports 的分组在匹配置换下恒等，仅用于历史对照。单一种子、冻结主干、按历史增益选择的机制案例，实验端无需重跑。

## 实验端 · UEA30 三组对照与 Pure‑2 · 2026-12-09

[查看配对汇总、逐项成绩和验证方案](results/triplet-20261209-092930.md)。北京时间 09:29:30 的快照含 288 组完整三方对照、11 项 Libras 纯主干。Pure、Frozen、Joint 等权准确率为 68.897%、71.185%、71.370%。Frozen 对 Pure 为 157 胜、89 平、42 负，对 Joint 为 147 胜、45 平、96 负。不同种子和骨干覆盖不齐，非五种子最终均值。TEST 参与选模与早停。

实验端已排队 Pure‑2，无需设计端重复运行。仅使用快照里已完成的 143 个 seed 2021 非空图配对。加载相同 Pure 最佳权重，不加图，重置 RAdam 后全模型续训。按对应 Frozen 的实际轮数、样本顺序和双 TEST 候选次数匹配，不因 Pure‑2 自身的早停计数提前截断。主比较为 Frozen − Pure‑2，同时报告 Pure‑2 − Pure。当前没有 Pure‑2 成绩。

## 280 设计端小试 · 第 279 批关系组织消融 · 2026-12-09

依据第 271 批 protocol.json、第 279 批 protocol.txt、交接记录 2d7dd05 及用户确认的后续问题。279 的 29 个非空集上，保留变量历史、关闭独立关系累积的分支相对纯模型 85 胜 43 平 17 负。保留该分支与冻结协议。独立关系递推的普遍收益未获支持。待检验的是原子图的关系组织能否在相同可训练支路之外带来增益。实验端记录目前未提供本消融结果。

设计端仅安排 NATOPS、HandMovementDirection、Heartbeat、PhonemeSpectra × 原五骨干，20 组，60 次新训练。四集含可变分组、存在提升空间，覆盖低、高重叠与不同样本规模，属于机制小试。原第 279 批和纯模型用已核验成绩。评分和原成员不重算。主对照用两份固定随机分组，分别在归属次数相同的已覆盖变量之间置换标签，保留每组大小、交叠格局、每个变量归属次数、投影形状、初值和参数量。只排除未改变实际拓扑或相互重复的方案。次对照在全部已覆盖变量间计算同一份异变量交互，让所有原有回写位置接收它。参数数目相同，全局组重复读入会降低有效秩，此对照检验分组表示的整体效果，不能单独归因于评分。三组保留相同的变量历史、反馈关闭、无关系累积、激活、回写层和冻结权重。只使用训练划分做数值敏感性检查。原 271/279 各自选定的纯骨干、分支初始哈希及共同轮次顺序必须一致。seed 2021。每轮双 TEST，首次按准确率减 1e−5 倍批均 CE 选优、同分覆盖、第二次报告，patience=10，满分停止。TEST accuracy used for checkpoint selection。

每个数据集和骨干内先平均两次置换准确率，再计算原图减随机、原图减全局，分别等权汇总。沿用 0.5 个百分点和胜多于负作为筛选标准，另要求至少 3/4 集的五骨干平均方向一致才优先扩大。反向达标则降低对应做法优先级。若只领先全局，保留分组方向，原成员选择未获支持。若只领先随机，优先检查全局替代。很小或混合不宣称等效，结合实际成员替换数、初始关系张量相对差、最终改判和改对错区分对照不敏感与影响抵消。纯骨干的对比只作背景。单种子，不外推联合训练。实验端无重复训练安排。

## 279 设计端 · 第 271 批关系记忆消融 · 2026-12-08

继承第 271 批 protocol.json 的迁移问题及分层判据。依据第 266 批的状态方程和第 271 批关闭反馈的实现，检验独立保留关系历史能否进一步提高分类准确率。旧 instant 仍有反馈，不能充当本轮对照。

复用第 271 批五个骨干的同一份已选纯模型及原图结果，冻结主干。固定第 241 批子图成员与顺序、原评分、16/32/128 维度、分支初始化、变量历史、关系观测与回写。每个有效时间点只将关系保留率置零，保持反馈为零。重新训练图和回写层。种子 2021，原归一化、批次、微批、训练顺序、两个 RAdam 与梯度裁剪不变。每轮 TEST 两次，第一次 accuracy − 1e−5 × 批均 CE 选优，同分覆盖，第二次报告。patience=10，满分停止。TEST accuracy used for checkpoint selection。结果限于冻结主干及该 TEST 选优协议。

主比较为原版减去无关系累积版，另列两版相对纯模型。每个骨干对原 24 个非空扩展集等权，平均至少 +0.5 个百分点且胜多于负则支持保留独立关系累积。平均不高于 −0.5 且负多于胜则降低在该骨干的优先级。其余未决，不宣称等效。五个骨干都满足才支持广泛迁移。另列原五集、29 个有效集、30 集含 Libras 同一纯模型回退、多子图集。核对初值、冻结权重、训练顺序、梯度及零回写一致性。记录改判、改对、改错与 logits 绝对变化。若改判多但相互抵消，缺乏稳定增益证据。若输出几乎不变，先检查路径和参照的分辨能力。结论仅涉及独立递推的增量，不能据此断言各子图已学到不同记忆周期。

设计端负责执行，实验端无需重复启动。

### 第 279 批结果 · 2026-12-09

已完成 145 次重新训练，Libras 五组复用纯模型。30 集 × 五骨干等权，纯模型 68.878%，无关系累积 71.254%，保留关系记忆 71.367%。29 个非空图数据集上，保留记忆相比无累积 25 胜、89 平、31 负，平均增加 0.117 个百分点。无累积相比纯模型 85 胜、43 平、17 负。15 个多子图数据集上，保留记忆平均增加 0.015 个百分点，12 胜、40 平、23 负。

原问题是独立关系累积是否带来跨骨干的额外增益。按预先指定的 24 个扩展集，LRU 增加 0.56 个百分点，5 胜、16 平、3 负，达到保留判据。Mamba-2、LinOSS、LrcSSM、Mamba-3 分别为 −0.04、+0.11、+0.04、−0.13 个百分点，均未决。当前结果不支持将独立关系记忆作为五个骨干共同获益的解释。保留变量历史的即时关系与回写路径值得保留，尚未单独分离图拓扑、额外参数和分支训练的贡献。

补充敏感性分析不改变原判据。LSST 上 LRU 的无累积版为 27.01%，保留记忆为 40.27%，纯模型为 43.23%。去掉 LSST 后，LRU 其余 23 个扩展集仅增加 0.003 个百分点。全部五个骨干在其余 23 个扩展集上的均值差为 −0.088 个百分点。单种子、冻结主干、TEST 参与选优，不能直接外推到从头联合训练或独立测试。

[第 279 批逐集对照与改判统计](ablation279/results.md)

## 278 设计端小试 · 2026-12-08

依据第271批 protocol.json、第273批 protocol.txt、第277批 protocol.txt 与同步记录 f35c945、第277批后用户确认的主路原始输入保护方案。271 的关系记忆能否在多个骨干改善分类仍是原问题。277 只检验了门的修改，未检验输入回写造成损失。延续原问题，只换关系使用位置和读写方式，原有评分、241 固定成员、原关系状态更新和禁用反馈保持不变。

同三集 RacketSports、NATOPS、Handwriting × LRU、Mamba-2。复用本机第277批重训的纯模型与原版参照。冻结组取同一最佳纯权重、271 图参数初始化和两个 RAdam，联合组取 273/ref 同一初值和一个 RAdam。逐项检查训练顺序、数据哈希和读写梯度，验证原主路读出与零增量一致性。seed 2021。每轮双 TEST，按首轮评估的 accuracy−1e−5×批均 CE 选优，同分覆盖，第二次报告。patience=10，满分停止。TEST accuracy used for checkpoint selection。

主预测为本轮相对同协议原版能否有更稳定的增益，同时对照纯模型。每种训练方式分开按六组合等权。平均至少+0.5个百分点、胜多于负且两骨干均不降则优先扩大。反向同条件则降低该方案优先级。混合、微小或集中于单个组合保留原参照，不能推断等效。分别统计改对、改错、改判。原 277 参照已能分辨改判，另在同一选优点关闭额外状态与置零查询关系输入，检查前16个 TRAIN 样本的信号幅度、门变化及 logits 变化，零增益参数以外另测非零门前向和反向。若路径几乎没改变输出则不能判关系无用，若明显改变但抵消则不支持稳定收益。一次替换不能分别归因于去掉输入回写、附加状态或门控。

### 本次配对结果

[可运行代码与条件](memory278/README.md)。设计端 12/12 完成，不派发实验端重训。各组合等权，差值按未舍入值计算，单位为百分点。

| 训练方式 | 纯骨干 | 原版 | 278 | 相对原版 | 胜/平/负 | 相对纯骨干 | 胜/平/负 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 冻结 | 69.19% | 71.08% | 69.76% | −1.32 | 0/1/5 | +0.58 | 2/4/0 |
| 联合 | 69.19% | 72.58% | 69.44% | −3.13 | 2/0/4 | +0.26 | 1/4/1 |

- 原预测是保护原始输入并引入条件记忆可以提高增益的稳定性。冻结版相对原版的 LRU、Mamba-2 分别 −1.94、−0.70，按预先判据降低优先级。联合版分别 −6.34、+0.07，差异集中，不能推断普遍退化。两种训练都保留原版作为参照。
- RacketSports 四项与纯骨干逐样本预测相同。NATOPS 联合 LRU 比纯骨干多答对 3 个，联合 Mamba-2 虽然比原版多答对 7 个，但与纯骨干预测完全相同。Handwriting 联合 LRU 从原版 255/850 降到 81/850，纯模型也是 81/850。其余五项联合结果相对原版平均 +0.34，两胜三负，仅用于说明均值敏感性。
- Handwriting 的 LRU 冻结组新增读出占原读出范数的 28.39%，比纯模型净增 20 个正确、比原版少 27 个。联合组该比例为 0.04%，模型选在第 9 轮，第 19 轮停止。数值取前 16 个 TRAIN 样本，只作幅度诊断。两种情况不能用同一个强度解释，本轮没有单独检验哪项改动造成差距。
- 训练协议和模型固定。前十项用 a303fd3db9，最后两项用 4b56d1ac31，差异仅在冻结组训练前的核验。Handwriting Mamba-2 首次复核历史 logits 最大差 0.000124，分类无变化，零增量与同进程原生模型逐值相同。独立进程再次核对后与历史逐值相同再启动。默认精度下额外扫描与逐步 FP32 相对误差小于 0.15%，独立 IEEE 点积检查低于 0.0001%。完成后逐项复核配对、共同轮次训练顺序、选优、权重和预测。

## 277 冻结与联合配对小试 · 2026-12-08

设计端完成三集 × 两骨干 × 七项，含 6 次纯模型、18 次冻结增强、18 次联合增强。[运行入口和复核说明](joint277/README.md)。沿用 241 固定成员、原变量门和回写。先比较历史参与保留的耦合版，再比较额外放开写入系数的独立版。三集只能描述趋势，方向一致且增益分散时优先扩验，反向降低优先级，混合结果保留参照。协议和判断范围见[原设计](relation277/README.md)。本次不改变实验端的 273 安排。

| 训练方式 | 纯模型 | 原版 | 耦合 | 独立 | 耦合比原版 | 独立比原版 |
|---|---:|---:|---:|---:|---:|---:|
| 冻结 271 | 69.19% | 71.08% | 70.64% | 70.62% | −0.45 | −0.46 |
| 联合 273 | 69.19% | 72.58% | 72.07% | 72.41% | −0.51 | −0.17 |

每个组合等权，差值按未舍入值计算，单位为百分点。对原判断的核对如下。

- 历史控制保留。耦合版在冻结与联合组分别 1 胜 4 平 1 负和 3 胜 1 平 2 负。Mamba-2 三集平均分别 +0.44、+0.38，LRU 分别 −1.33、−1.39。Handwriting 的 LRU 联合组纠正 66 个却新增 108 个错误，保留门的历史干预差值为 0.195。历史能改变更新，分类改善未稳定出现。
- 放开写入。独立版对耦合版在冻结与联合组分别 −0.012、+0.341。联合组 2 胜 1 平 3 负，Handwriting 的 LRU 从 213 提至 235，仍低于原版 255。该组独立写入偏差 0.290，原始状态绝对峰值由 0.55 增至 4.93。诊断取前 16 个 TRAIN 样本，无法由此判断下降成因。
- 本轮两版都不替换原版。Mamba-2 上独立版联合训练比原版平均 +0.63，NATOPS 仍低于纯模型。仅限小试信号。冻结和联合训练流程不同，不能归因于冻结一项。

已按本轮重训参照核对数据、骨干初值、相同训练方式内的公共参数初值及共同轮次顺序、选优轨迹、权重摘要、logits 与逐样本变化。历史纯模型权重只有 RacketSports 和 NATOPS 的 LRU 两项逐张量摘要完全一致。Handwriting 的 Mamba-2 纯模型、冻结参照和联合参照与历史分别相差 −1、−1、+1 个样本。冻结 Handwriting LRU 耦合组第 19 轮备份后启用 CUDA Graph，重算全部 33 轮与接续结果完全一致。其余 Handwriting 冻结新版及全部联合新版从第 1 轮启用加速。TEST 参与选优。

## 277 结构设计 · 2026-12-08

以 271/no_feedback 为参照，保留冻结主干、固定子图、变量记忆和原回写。新增 [关系状态更新](relation277/relation.py) 及[判据与启动方式](relation277/README.md)。先比较由当前关系和历史关系共同产生时间步长的 coupled，再检查 independent 是否需要独立写入。两版在初值上均还原 271。既有 273 训练不变，未安排其他机器运行 277。

设计端完成四组 LRU 配置的非零回写、因果掩码、历史干预、梯度与状态隔离检查。三集 × 两骨干 × 四组共 24 项真实数据入口检查通过。只验证实现和表达能力，未得到 277 的正式准确率。零回写和控制头零初始化会延后控制器收到有效梯度的时间，后续核对实际保留门差异与写入偏差。

## 271 代码核对 · 2026-12-08

设计端已提供 [271 模型](frozen271/model271.py)、[冻结训练入口](frozen271/train.py) 和 [独立核验说明](frozen271/README.md)。在本目录运行 `python frozen271/check.py` 即可用合成输入核对原版前向、梯度和同权重的 273/ref。加 `--all` 校验五骨干全部初始化。原先的 273 联合训练任务、源文件和配置均保持不变，未派发重训。

设计端通过 150 个骨干初始化、145 个非空分支初始化、3 组原实现数值探针及 3 集 × 5 骨干的真实权重回放。同次运行原版与迁移版 logits 差值为零。重训后可查 `matches_historical_base`，确认所选纯模型是否也与历史权重相同。实验端若已另写实现，先用相同数据与权重比对，记录实际提交及差异。

## 当前交接 · 2026-12-08

| 机器 | 负责的工作 | 本轮状态 |
|---|---|---|
| 设计端（原开发机） | 结构设计、代码实现、正确性检查、小规模配对验证 | 273 小试 42/42 完成，保留 ref。274 回归 8/12 对，已暂停。275 仅做预检。276 换图小试 6/6 完成 |
| 实验端（另一台机器） | 大规模实验、进度维护、失败定位、逐集与跨骨干分析 | 用户已派发五骨干 × UEA 30 集分类联合训练。实际运行进度由实验端回填 |

交接的代码起点为 [c8feb8f](https://github.com/zz-grade/Graph_MTS_Mamba/commit/c8feb8f738a6fe853bbcd25b6c7649d73710d355)。本轮需要区分的解释是增益能否跨数据集保留，以及均值是否由个别数据集拉高。五骨干 × 30 集为 150 个骨干与数据集组合。实际训练组、运行版本、有效配对和空图情况由实验端记录，设计端不重复派发。第 272 批保持暂停。

### 每次交接记什么

1. **设计端交付** 记录任务短名、代码提交、父版本、只改了什么、哪些条件不变、小试结果和待检验预测。注明已安排的对照组、数据集、种子和判据，写清提升、下降或差异很小时各能判断什么。
2. **实验端接收** 记录实际提交号与范围、运行环境、计划总数、已完成、失败和跳过数量。长任务使用固定版本，后续结构修改另起任务。进度脚本统计已建档项，手工记录的计划总数另列。
3. **实验端回传** 仅在同数据集、同骨干、同训练条件下做配对。逐集列正确数、准确率和差值（百分点），分骨干给等权均值、胜平负及有效配对数。列出主要增益与退化来源、去掉影响最大一集后的变化、失败或空图项及可能的协议差异。明确区分观测、解释与证据不足的部分。
4. **设计端接续** 对照原判据，说明哪些设计保留、哪些证据支持修正、哪些仍待检验。只修改证据直接指向的部分。分析写在自动生成区段外，避免刷新进度时被覆盖。

## 2026-12-08 · 设计端 · 273

**研究问题**　以 271 批关闭反馈的结构为起点，在固定子图和纯骨干初值不变时，联合训练能否保留分类增益？改变编码、记忆或回写宽度是否比原配置更好？

| 版本 | 结构与训练 | 进度与用途 |
|---|---|---|
| 271 | 纯骨干先选优，再冻结骨干训练增强模块 | 历史参照。不能作为联合训练结果 |
| 272 | 预测、插补的冻结版 | 28/40，暂停。此目录不运行连续值任务 |
| 273 | 主干和关系模块同时从头训练。保留固定子图与无反馈关系递推。变量卷积取自实时主干，允许反传 | 3 集 × 2 骨干 × 7 个图配置，42/42。6 个配对纯模型来自 267 批，已核对初值和共同轮训练顺序 |

**原始结果**　单种子 2021，TEST 参与选优。以下按测试集正确数统计，每个数据集和每个骨干等权。冻结版代码见上方 271 入口，冻结成绩不混入这里的均值。

| 数据集 | 骨干 | 纯模型 | 联合 ref | 变化（百分点） |
|---|---|---:|---:|---:|
| RacketSports | LRU | 134/152 | 136/152 | +1.32 |
| RacketSports | Mamba-2 | 138/152 | 140/152 | +1.32 |
| NATOPS | LRU | 169/180 | 167/180 | −1.11 |
| NATOPS | Mamba-2 | 175/180 | 168/180 | −3.89 |
| Handwriting | LRU | 81/850 | 255/850 | +20.47 |
| Handwriting | Mamba-2 | 303/850 | 320/850 | +2.00 |

| 配置 | 编码 / 状态 / 回写中间维度 | 六组平均准确率 | 相对 ref（百分点） | 胜/平/负 |
|---|---|---:|---:|---:|
| ref | 16/32/128 | 72.556% | 0 | — |
| enc8 | 8/32/128 | 72.276% | −0.281 | 2/1/3 |
| enc32 | 32/32/128 | 71.758% | −0.798 | 1/1/4 |
| state16 | 16/16/128 | 71.739% | −0.817 | 2/0/4 |
| state64 | 16/64/128 | 71.429% | −1.127 | 3/0/3 |
| read32 | 16/32/32 | 71.778% | −0.778 | 1/0/5 |
| read64 | 16/32/64 | 71.893% | −0.663 | 1/1/4 |

**判据和决定**　预先约定更换默认宽度需要平均提升至少 0.5 个百分点、胜多于负、两个骨干平均均不下降且至少两集跨骨干均值上升。无候选达标，保留 ref。各配置的测量评分和选图都没变，无法据此评价选图优劣。

原宽度相对纯模型平均 +3.350 个百分点，4 胜 2 负。LRU 平均 +6.892，Mamba-2 平均 −0.191。预设的单骨干继续条件为平均至少 +0.5 且胜多于负，只有 LRU 达到。去掉 Handwriting 整集后平均 −0.592。现有证据不足以宣称跨骨干普遍有效。未完成五骨干、30 集的联合训练。

**迁移核验**　独立入口读取 UEA 原始文件。RacketSports 四组复跑的正确数及最佳轮次与本机记录吻合，LRU 两组最佳轮均为 26，Mamba-2 分别为 26 和 31。Mamba-2 的交叉熵存在小差异，不能保证逐位复现。其余三种骨干仅做运行检查，未纳入本轮排名。

## 两台机器怎样接续

1. 在 Git 工作副本中开始新任务前执行 `git pull --ff-only`。独立开发工作区直接读取远端最新记录。先确认版本、数据集、骨干、配置和负责机器。两台机器使用不同的任务短名和输出目录。
2. 改结构时在下方手工追加日期、任务名、父版本或提交号、改动、保持项、比较对象、事先判据和预计范围。把代码、配置和说明放在同一提交里。主干或选图有变化时分开汇报。
3. 在本目录用 `python sync_progress.py --run serverA-273-v1 --out runs/serverA-273-v1 --write` 汇总。相同短名只更新自己的区段，其他记录保留。未完成的训练不报最佳成绩。跨机器续跑需另行传递本地断点，Git 只同步源码与记录。
4. 复核 `git diff -- SYNC.md`，用 `git add SYNC.md`、`git commit -m "Update serverA 273 progress"`、`git pull --rebase`、`git push` 同步。冲突时保留两边不同任务的记录。此脚本不会自动提交或推送。
5. 收尾补上已完成数量、配对结果、异常和下一步决定。涉及 TEST 选优的结果始终标明，不能称为独立测试。不要提交本机路径、密钥、样本、逐样本标签、权重和日志。

## 后续结构变更与实验进度

<!-- begin local-273-check -->
### local-273-check

已完成 4/4 个已建档任务。未派发的任务不计入分母。TEST 参与选优。

| 数据集 | 骨干 | 组 | 宽度 | 种子 | 微批 | 最佳/总轮 | 正确数与准确率 | 源码摘要 | 配置摘要 |
|---|---|---|---|---:|---:|---:|---|---|---|
| RacketSports | lru | pure | — | 2021 | 16 | 26/36 | 134/152 (88.16%) | 6318d41d69 | 1a9dea9a6b |
| RacketSports | lru | ref | 16/32/128 | 2021 | 16 | 26/36 | 136/152 (89.47%) | 6318d41d69 | 1a9dea9a6b |
| RacketSports | mamba2 | pure | — | 2021 | 16 | 26/36 | 138/152 (90.79%) | 6318d41d69 | 1a9dea9a6b |
| RacketSports | mamba2 | ref | 16/32/128 | 2021 | 16 | 31/41 | 140/152 (92.11%) | 6318d41d69 | 1a9dea9a6b |
<!-- end local-273-check -->

### 2026-12-08 · 设计端 · 276 冻结主干换图小试

沿用 271 的冻结主干和关闭反馈结构，这六个原始对照来自 267 的 no_feedback。只换用 256 保存的固定子图，从第二跳起额外乘 0.9，按覆盖缺口补中心。原评分不变，子图归属变化会改变投影参数量。seed 2021，双 TEST，patience=10。TEST accuracy used for checkpoint selection。设计端独立试验，保留 273 联合训练安排。

| 数据集 | 骨干 | 271 正确数 | 276 正确数 | 变化（百分点） |
|---|---|---:|---:|---:|
| RacketSports | LRU | 138/152 | 136/152 | −1.316 |
| RacketSports | Mamba-2 | 140/152 | 138/152 | −1.316 |
| Handwriting | LRU | 128/850 | 163/850 | +4.118 |
| Handwriting | Mamba-2 | 305/850 | 304/850 | −0.118 |
| NATOPS | LRU | 171/180 | 170/180 | −0.556 |
| NATOPS | Mamba-2 | 176/180 | 176/180 | 0.000 |

RacketSports 子图大小 [4,6] → [3,6]，覆盖保持 6/6。Handwriting [2] → [2,2]，覆盖 2/3 → 3/3。NATOPS [20,15,7] → [17,2,2,2,2,2]，覆盖 21/24 → 22/24。

LRU 平均 +0.749 个百分点，1 胜 2 负。Mamba-2 平均 −0.478 个百分点，1 平 2 负。合计 +0.135 个百分点，去掉 Handwriting 后 −0.797 个百分点。两个骨干均未达到预定扩大条件（平均至少 +0.5 个百分点且胜多于负）。保留 271 默认图，衰减与补中心各自的作用仍未确定。

<!-- begin design-277-frozen -->
### design-277-frozen

已完成 24/24 个已建档任务。未派发的任务不计入分母。TEST 参与选优。

| 数据集 | 骨干 | 组 | 宽度 | 种子 | 微批 | 最佳/总轮 | 正确数与准确率 | 源码摘要 | 配置摘要 |
|---|---|---|---|---:|---:|---:|---|---|---|
| Handwriting | lru | coupled | 16/32/128 | 2021 | 16 | 23/33 | 94/850 (11.06%) | ec9d9e7d7b | e1207f9d3a |
| Handwriting | lru | independent | 16/32/128 | 2021 | 16 | 24/34 | 99/850 (11.65%) | ec9d9e7d7b | e1207f9d3a |
| Handwriting | lru | no_feedback | 16/32/128 | 2021 | 16 | 75/85 | 128/850 (15.06%) | ec9d9e7d7b | e1207f9d3a |
| Handwriting | lru | pure | — | 2021 | 16 | 9/19 | 81/850 (9.53%) | ec9d9e7d7b | e1207f9d3a |
| Handwriting | mamba2 | coupled | 16/32/128 | 2021 | 16 | 4/14 | 304/850 (35.76%) | ec9d9e7d7b | e1207f9d3a |
| Handwriting | mamba2 | independent | 16/32/128 | 2021 | 16 | 4/14 | 304/850 (35.76%) | ec9d9e7d7b | e1207f9d3a |
| Handwriting | mamba2 | no_feedback | 16/32/128 | 2021 | 16 | 4/14 | 304/850 (35.76%) | ec9d9e7d7b | e1207f9d3a |
| Handwriting | mamba2 | pure | — | 2021 | 16 | 43/53 | 302/850 (35.53%) | ec9d9e7d7b | e1207f9d3a |
| NATOPS | lru | coupled | 16/32/128 | 2021 | 16 | 5/15 | 171/180 (95.00%) | ec9d9e7d7b | e164b3b703 |
| NATOPS | lru | independent | 16/32/128 | 2021 | 16 | 5/15 | 171/180 (95.00%) | ec9d9e7d7b | e164b3b703 |
| NATOPS | lru | no_feedback | 16/32/128 | 2021 | 16 | 5/15 | 171/180 (95.00%) | ec9d9e7d7b | e164b3b703 |
| NATOPS | lru | pure | — | 2021 | 16 | 39/49 | 169/180 (93.89%) | ec9d9e7d7b | e164b3b703 |
| NATOPS | mamba2 | coupled | 16/32/128 | 2021 | 16 | 14/24 | 176/180 (97.78%) | ec9d9e7d7b | e164b3b703 |
| NATOPS | mamba2 | independent | 16/32/128 | 2021 | 16 | 14/24 | 176/180 (97.78%) | ec9d9e7d7b | e164b3b703 |
| NATOPS | mamba2 | no_feedback | 16/32/128 | 2021 | 16 | 14/24 | 176/180 (97.78%) | ec9d9e7d7b | e164b3b703 |
| NATOPS | mamba2 | pure | — | 2021 | 16 | 21/31 | 175/180 (97.22%) | ec9d9e7d7b | e164b3b703 |
| RacketSports | lru | coupled | 16/32/128 | 2021 | 16 | 16/26 | 138/152 (90.79%) | ec9d9e7d7b | 1a9dea9a6b |
| RacketSports | lru | independent | 16/32/128 | 2021 | 16 | 23/33 | 138/152 (90.79%) | ec9d9e7d7b | 1a9dea9a6b |
| RacketSports | lru | no_feedback | 16/32/128 | 2021 | 16 | 33/43 | 138/152 (90.79%) | ec9d9e7d7b | 1a9dea9a6b |
| RacketSports | lru | pure | — | 2021 | 16 | 26/36 | 134/152 (88.16%) | ec9d9e7d7b | 1a9dea9a6b |
| RacketSports | mamba2 | coupled | 16/32/128 | 2021 | 16 | 41/51 | 142/152 (93.42%) | ec9d9e7d7b | 1a9dea9a6b |
| RacketSports | mamba2 | independent | 16/32/128 | 2021 | 16 | 33/43 | 141/152 (92.76%) | ec9d9e7d7b | 1a9dea9a6b |
| RacketSports | mamba2 | no_feedback | 16/32/128 | 2021 | 16 | 30/40 | 140/152 (92.11%) | ec9d9e7d7b | 1a9dea9a6b |
| RacketSports | mamba2 | pure | — | 2021 | 16 | 26/36 | 138/152 (90.79%) | ec9d9e7d7b | 1a9dea9a6b |
<!-- end design-277-frozen -->

<!-- begin design-277-joint -->
### design-277-joint

已完成 18/18 个已建档任务。未派发的任务不计入分母。TEST 参与选优。

| 数据集 | 骨干 | 组 | 宽度 | 种子 | 微批 | 最佳/总轮 | 正确数与准确率 | 源码摘要 | 配置摘要 |
|---|---|---|---|---:|---:|---:|---|---|---|
| Handwriting | lru | coupled | 16/32/128 | 2021 | 16 | 76/86 | 213/850 (25.06%) | 93ccb94c2a | e1207f9d3a |
| Handwriting | lru | independent | 16/32/128 | 2021 | 16 | 65/75 | 235/850 (27.65%) | 93ccb94c2a | e1207f9d3a |
| Handwriting | lru | ref | 16/32/128 | 2021 | 16 | 83/93 | 255/850 (30.00%) | 93ccb94c2a | e1207f9d3a |
| Handwriting | mamba2 | coupled | 16/32/128 | 2021 | 16 | 44/54 | 325/850 (38.24%) | 93ccb94c2a | e1207f9d3a |
| Handwriting | mamba2 | independent | 16/32/128 | 2021 | 16 | 44/54 | 323/850 (38.00%) | 93ccb94c2a | e1207f9d3a |
| Handwriting | mamba2 | ref | 16/32/128 | 2021 | 16 | 44/54 | 321/850 (37.76%) | 93ccb94c2a | e1207f9d3a |
| NATOPS | lru | coupled | 16/32/128 | 2021 | 16 | 12/22 | 166/180 (92.22%) | 93ccb94c2a | e164b3b703 |
| NATOPS | lru | independent | 16/32/128 | 2021 | 16 | 12/22 | 166/180 (92.22%) | 93ccb94c2a | e164b3b703 |
| NATOPS | lru | ref | 16/32/128 | 2021 | 16 | 12/22 | 167/180 (92.78%) | 93ccb94c2a | e164b3b703 |
| NATOPS | mamba2 | coupled | 16/32/128 | 2021 | 16 | 17/27 | 168/180 (93.33%) | 93ccb94c2a | e164b3b703 |
| NATOPS | mamba2 | independent | 16/32/128 | 2021 | 16 | 37/47 | 171/180 (95.00%) | 93ccb94c2a | e164b3b703 |
| NATOPS | mamba2 | ref | 16/32/128 | 2021 | 16 | 17/27 | 168/180 (93.33%) | 93ccb94c2a | e164b3b703 |
| RacketSports | lru | coupled | 16/32/128 | 2021 | 16 | 35/45 | 138/152 (90.79%) | 93ccb94c2a | 1a9dea9a6b |
| RacketSports | lru | independent | 16/32/128 | 2021 | 16 | 20/30 | 136/152 (89.47%) | 93ccb94c2a | 1a9dea9a6b |
| RacketSports | lru | ref | 16/32/128 | 2021 | 16 | 26/36 | 136/152 (89.47%) | 93ccb94c2a | 1a9dea9a6b |
| RacketSports | mamba2 | coupled | 16/32/128 | 2021 | 16 | 31/41 | 141/152 (92.76%) | 93ccb94c2a | 1a9dea9a6b |
| RacketSports | mamba2 | independent | 16/32/128 | 2021 | 16 | 30/40 | 140/152 (92.11%) | 93ccb94c2a | 1a9dea9a6b |
| RacketSports | mamba2 | ref | 16/32/128 | 2021 | 16 | 31/41 | 140/152 (92.11%) | 93ccb94c2a | 1a9dea9a6b |
<!-- end design-277-joint -->

<!-- begin design-278-frozen -->
### design-278-frozen

已完成 6/6 个已建档任务。未派发的任务不计入分母。TEST 参与选优。

| 数据集 | 骨干 | 组 | 宽度 | 种子 | 微批 | 最佳/总轮 | 正确数与准确率 | 源码摘要 | 配置摘要 |
|---|---|---|---|---:|---:|---:|---|---|---|
| Handwriting | lru | conditional | 16/32/128 | 2021 | 16 | 98/100 | 101/850 (11.88%) | a303fd3db9 | e1207f9d3a |
| Handwriting | mamba2 | conditional | 16/32/8 | 2021 | 16 | 7/17 | 302/850 (35.53%) | 4b56d1ac31 | e1207f9d3a |
| NATOPS | lru | conditional | 16/32/128 | 2021 | 16 | 49/59 | 171/180 (95.00%) | a303fd3db9 | e164b3b703 |
| NATOPS | mamba2 | conditional | 16/32/8 | 2021 | 16 | 63/73 | 175/180 (97.22%) | a303fd3db9 | e164b3b703 |
| RacketSports | lru | conditional | 16/32/128 | 2021 | 16 | 16/26 | 134/152 (88.16%) | a303fd3db9 | 1a9dea9a6b |
| RacketSports | mamba2 | conditional | 16/32/8 | 2021 | 16 | 1/11 | 138/152 (90.79%) | a303fd3db9 | 1a9dea9a6b |
<!-- end design-278-frozen -->

<!-- begin design-278-joint -->
### design-278-joint

已完成 6/6 个已建档任务。未派发的任务不计入分母。TEST 参与选优。

| 数据集 | 骨干 | 组 | 宽度 | 种子 | 微批 | 最佳/总轮 | 正确数与准确率 | 源码摘要 | 配置摘要 |
|---|---|---|---|---:|---:|---:|---|---|---|
| Handwriting | lru | conditional | 16/32/128 | 2021 | 16 | 9/19 | 81/850 (9.53%) | a303fd3db9 | e1207f9d3a |
| Handwriting | mamba2 | conditional | 16/32/8 | 2021 | 16 | 48/58 | 301/850 (35.41%) | 4b56d1ac31 | e1207f9d3a |
| NATOPS | lru | conditional | 16/32/128 | 2021 | 16 | 61/71 | 172/180 (95.56%) | a303fd3db9 | e164b3b703 |
| NATOPS | mamba2 | conditional | 16/32/8 | 2021 | 16 | 21/31 | 175/180 (97.22%) | a303fd3db9 | e164b3b703 |
| RacketSports | lru | conditional | 16/32/128 | 2021 | 16 | 26/36 | 134/152 (88.16%) | a303fd3db9 | 1a9dea9a6b |
| RacketSports | mamba2 | conditional | 16/32/8 | 2021 | 16 | 26/36 | 138/152 (90.79%) | a303fd3db9 | 1a9dea9a6b |
<!-- end design-278-joint -->

<!-- begin design-279-instant -->
### design-279-instant

已完成 145/145 个已建档任务。未派发的任务不计入分母。TEST 参与选优。

| 数据集 | 骨干 | 组 | 宽度 | 种子 | 微批 | 最佳/总轮 | 正确数与准确率 | 源码摘要 | 配置摘要 |
|---|---|---|---|---:|---:|---:|---|---|---|
| ArticularyWordRecognition | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 290/300 (96.67%) | cf115497db | 591d07dd2f |
| ArticularyWordRecognition | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 271/300 (90.33%) | cf115497db | 591d07dd2f |
| ArticularyWordRecognition | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 277/300 (92.33%) | cf115497db | 591d07dd2f |
| ArticularyWordRecognition | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 292/300 (97.33%) | cf115497db | 591d07dd2f |
| ArticularyWordRecognition | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 294/300 (98.00%) | cf115497db | 591d07dd2f |
| AtrialFibrillation | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 22/32 | 6/15 (40.00%) | cf115497db | 5e76d47c17 |
| AtrialFibrillation | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 100/100 | 8/15 (53.33%) | cf115497db | 5e76d47c17 |
| AtrialFibrillation | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 41/51 | 6/15 (40.00%) | cf115497db | 5e76d47c17 |
| AtrialFibrillation | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 9/19 | 6/15 (40.00%) | cf115497db | 5e76d47c17 |
| AtrialFibrillation | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 6/15 (40.00%) | cf115497db | 5e76d47c17 |
| BasicMotions | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/1 | 40/40 (100.00%) | cf115497db | 44e564eab0 |
| BasicMotions | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 100/100 | 40/40 (100.00%) | cf115497db | 44e564eab0 |
| BasicMotions | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 80/80 | 40/40 (100.00%) | cf115497db | 44e564eab0 |
| BasicMotions | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/1 | 40/40 (100.00%) | cf115497db | 44e564eab0 |
| BasicMotions | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/1 | 40/40 (100.00%) | cf115497db | 44e564eab0 |
| CharacterTrajectories | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 4/14 | 1425/1436 (99.23%) | cf115497db | 1e27ad119d |
| CharacterTrajectories | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 22/32 | 1383/1436 (96.31%) | cf115497db | 1e27ad119d |
| CharacterTrajectories | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 1412/1436 (98.33%) | cf115497db | 1e27ad119d |
| CharacterTrajectories | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 1418/1436 (98.75%) | cf115497db | 1e27ad119d |
| CharacterTrajectories | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 31/41 | 1424/1436 (99.16%) | cf115497db | 1e27ad119d |
| Cricket | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 78/88 | 71/72 (98.61%) | cf115497db | 23ca55ede5 |
| Cricket | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 4/14 | 66/72 (91.67%) | cf115497db | 23ca55ede5 |
| Cricket | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 89/99 | 67/72 (93.06%) | cf115497db | 23ca55ede5 |
| Cricket | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 70/72 (97.22%) | cf115497db | 23ca55ede5 |
| Cricket | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 19/29 | 71/72 (98.61%) | cf115497db | 23ca55ede5 |
| DuckDuckGeese | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 1 | 13/23 | 35/50 (70.00%) | cf115497db | 8511c1a064 |
| DuckDuckGeese | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 1 | 1/11 | 34/50 (68.00%) | cf115497db | 8511c1a064 |
| DuckDuckGeese | lru | instant_no_feedback | 16/32/128 | 2021 | 1 | 6/16 | 35/50 (70.00%) | cf115497db | 8511c1a064 |
| DuckDuckGeese | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 1 | 1/11 | 33/50 (66.00%) | cf115497db | 8511c1a064 |
| DuckDuckGeese | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 1 | 7/17 | 30/50 (60.00%) | cf115497db | 8511c1a064 |
| EigenWorms | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 4 | 37/47 | 104/131 (79.39%) | cf115497db | 90aeb35b17 |
| EigenWorms | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 4 | 8/18 | 81/131 (61.83%) | cf115497db | 90aeb35b17 |
| EigenWorms | lru | instant_no_feedback | 16/32/128 | 2021 | 4 | 1/11 | 104/131 (79.39%) | cf115497db | 90aeb35b17 |
| EigenWorms | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 4 | 30/40 | 111/131 (84.73%) | cf115497db | 90aeb35b17 |
| EigenWorms | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 4 | 35/45 | 110/131 (83.97%) | cf115497db | 90aeb35b17 |
| Epilepsy | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 64/74 | 132/138 (95.65%) | cf115497db | 04e331926d |
| Epilepsy | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 23/33 | 97/138 (70.29%) | cf115497db | 04e331926d |
| Epilepsy | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 24/34 | 134/138 (97.10%) | cf115497db | 04e331926d |
| Epilepsy | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 97/100 | 135/138 (97.83%) | cf115497db | 04e331926d |
| Epilepsy | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 130/138 (94.20%) | cf115497db | 04e331926d |
| ERing | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 7/17 | 244/270 (90.37%) | cf115497db | ca7855cbf6 |
| ERing | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 26/36 | 82/270 (30.37%) | cf115497db | ca7855cbf6 |
| ERing | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 230/270 (85.19%) | cf115497db | ca7855cbf6 |
| ERing | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 43/53 | 245/270 (90.74%) | cf115497db | ca7855cbf6 |
| ERing | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 240/270 (88.89%) | cf115497db | ca7855cbf6 |
| EthanolConcentration | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 77/263 (29.28%) | cf115497db | be6933480c |
| EthanolConcentration | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 5/15 | 82/263 (31.18%) | cf115497db | be6933480c |
| EthanolConcentration | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 3/13 | 84/263 (31.94%) | cf115497db | be6933480c |
| EthanolConcentration | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 81/263 (30.80%) | cf115497db | be6933480c |
| EthanolConcentration | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 4/14 | 83/263 (31.56%) | cf115497db | be6933480c |
| FaceDetection | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 2380/3524 (67.54%) | cf115497db | 50027ccc29 |
| FaceDetection | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 1992/3524 (56.53%) | cf115497db | 50027ccc29 |
| FaceDetection | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 3/13 | 2406/3524 (68.27%) | cf115497db | 50027ccc29 |
| FaceDetection | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 21/31 | 2364/3524 (67.08%) | cf115497db | 50027ccc29 |
| FaceDetection | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 2265/3524 (64.27%) | cf115497db | 50027ccc29 |
| FingerMovements | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 10/20 | 57/100 (57.00%) | cf115497db | 540046c3a8 |
| FingerMovements | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 5/15 | 53/100 (53.00%) | cf115497db | 540046c3a8 |
| FingerMovements | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 54/100 (54.00%) | cf115497db | 540046c3a8 |
| FingerMovements | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 59/100 (59.00%) | cf115497db | 540046c3a8 |
| FingerMovements | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 58/100 (58.00%) | cf115497db | 540046c3a8 |
| HandMovementDirection | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 48/74 (64.86%) | cf115497db | 27b127030a |
| HandMovementDirection | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 30/74 (40.54%) | cf115497db | 27b127030a |
| HandMovementDirection | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 25/74 (33.78%) | cf115497db | 27b127030a |
| HandMovementDirection | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 45/74 (60.81%) | cf115497db | 27b127030a |
| HandMovementDirection | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 46/74 (62.16%) | cf115497db | 27b127030a |
| Handwriting | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 476/850 (56.00%) | cf115497db | e1207f9d3a |
| Handwriting | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 23/33 | 45/850 (5.29%) | cf115497db | e1207f9d3a |
| Handwriting | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 23/33 | 95/850 (11.18%) | cf115497db | e1207f9d3a |
| Handwriting | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 4/14 | 304/850 (35.76%) | cf115497db | e1207f9d3a |
| Handwriting | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 10/20 | 391/850 (46.00%) | cf115497db | e1207f9d3a |
| Heartbeat | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 162/205 (79.02%) | cf115497db | f73f0eae0e |
| Heartbeat | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 155/205 (75.61%) | cf115497db | f73f0eae0e |
| Heartbeat | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 7/17 | 161/205 (78.54%) | cf115497db | f73f0eae0e |
| Heartbeat | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 160/205 (78.05%) | cf115497db | f73f0eae0e |
| Heartbeat | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 6/16 | 163/205 (79.51%) | cf115497db | f73f0eae0e |
| InsectWingbeat | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 13/23 | 15717/25000 (62.87%) | cf115497db | 5e5ee875d3 |
| InsectWingbeat | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 12/22 | 14241/25000 (56.96%) | cf115497db | 5e5ee875d3 |
| InsectWingbeat | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 18/28 | 15745/25000 (62.98%) | cf115497db | 5e5ee875d3 |
| InsectWingbeat | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 11/21 | 15859/25000 (63.44%) | cf115497db | 5e5ee875d3 |
| InsectWingbeat | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 18/28 | 15957/25000 (63.83%) | cf115497db | 5e5ee875d3 |
| JapaneseVowels | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 361/370 (97.57%) | cf115497db | bc310a481a |
| JapaneseVowels | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 352/370 (95.14%) | cf115497db | bc310a481a |
| JapaneseVowels | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 367/370 (99.19%) | cf115497db | bc310a481a |
| JapaneseVowels | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 364/370 (98.38%) | cf115497db | bc310a481a |
| JapaneseVowels | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 361/370 (97.57%) | cf115497db | bc310a481a |
| LSST | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 20/30 | 1115/2466 (45.21%) | cf115497db | 6e671d3af1 |
| LSST | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 628/2466 (25.47%) | cf115497db | 6e671d3af1 |
| LSST | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 7/17 | 666/2466 (27.01%) | cf115497db | 6e671d3af1 |
| LSST | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 1045/2466 (42.38%) | cf115497db | 6e671d3af1 |
| LSST | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 1068/2466 (43.31%) | cf115497db | 6e671d3af1 |
| MotorImagery | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 2 | 1/11 | 54/100 (54.00%) | cf115497db | f164aa0633 |
| MotorImagery | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 2 | 1/11 | 51/100 (51.00%) | cf115497db | f164aa0633 |
| MotorImagery | lru | instant_no_feedback | 16/32/128 | 2021 | 2 | 1/11 | 54/100 (54.00%) | cf115497db | f164aa0633 |
| MotorImagery | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 2 | 1/11 | 50/100 (50.00%) | cf115497db | f164aa0633 |
| MotorImagery | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 2 | 1/11 | 53/100 (53.00%) | cf115497db | f164aa0633 |
| NATOPS | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 159/180 (88.33%) | cf115497db | e164b3b703 |
| NATOPS | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 4/14 | 155/180 (86.11%) | cf115497db | e164b3b703 |
| NATOPS | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 5/15 | 171/180 (95.00%) | cf115497db | e164b3b703 |
| NATOPS | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 177/180 (98.33%) | cf115497db | e164b3b703 |
| NATOPS | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 14/24 | 175/180 (97.22%) | cf115497db | e164b3b703 |
| PEMS-SF | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 3 | 8/18 | 139/173 (80.35%) | cf115497db | a173f070e4 |
| PEMS-SF | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 3 | 4/14 | 136/173 (78.61%) | cf115497db | a173f070e4 |
| PEMS-SF | lru | instant_no_feedback | 16/32/128 | 2021 | 3 | 32/42 | 139/173 (80.35%) | cf115497db | a173f070e4 |
| PEMS-SF | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 3 | 16/26 | 139/173 (80.35%) | cf115497db | a173f070e4 |
| PEMS-SF | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 3 | 14/24 | 138/173 (79.77%) | cf115497db | a173f070e4 |
| PenDigits | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 8/18 | 3456/3498 (98.80%) | cf115497db | 4b3b1b8420 |
| PenDigits | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 16/26 | 3456/3498 (98.80%) | cf115497db | 4b3b1b8420 |
| PenDigits | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 7/17 | 3419/3498 (97.74%) | cf115497db | 4b3b1b8420 |
| PenDigits | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 21/31 | 3459/3498 (98.89%) | cf115497db | 4b3b1b8420 |
| PenDigits | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 12/22 | 3461/3498 (98.94%) | cf115497db | 4b3b1b8420 |
| PhonemeSpectra | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 27/37 | 878/3353 (26.19%) | cf115497db | f9979e5db5 |
| PhonemeSpectra | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 27/37 | 888/3353 (26.48%) | cf115497db | f9979e5db5 |
| PhonemeSpectra | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 7/17 | 877/3353 (26.16%) | cf115497db | f9979e5db5 |
| PhonemeSpectra | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 9/19 | 925/3353 (27.59%) | cf115497db | f9979e5db5 |
| PhonemeSpectra | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 3/13 | 846/3353 (25.23%) | cf115497db | f9979e5db5 |
| RacketSports | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 15/25 | 134/152 (88.16%) | cf115497db | 1a9dea9a6b |
| RacketSports | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 58/68 | 128/152 (84.21%) | cf115497db | 1a9dea9a6b |
| RacketSports | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 17/27 | 139/152 (91.45%) | b19659150a | 1a9dea9a6b |
| RacketSports | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 36/46 | 140/152 (92.11%) | b19659150a | 1a9dea9a6b |
| RacketSports | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 24/34 | 138/152 (90.79%) | cf115497db | 1a9dea9a6b |
| SelfRegulationSCP1 | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 262/293 (89.42%) | cf115497db | 1adb94b211 |
| SelfRegulationSCP1 | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 5/15 | 255/293 (87.03%) | cf115497db | 1adb94b211 |
| SelfRegulationSCP1 | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 259/293 (88.40%) | cf115497db | 1adb94b211 |
| SelfRegulationSCP1 | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 263/293 (89.76%) | cf115497db | 1adb94b211 |
| SelfRegulationSCP1 | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 262/293 (89.42%) | cf115497db | 1adb94b211 |
| SelfRegulationSCP2 | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 104/180 (57.78%) | cf115497db | 9b483a6634 |
| SelfRegulationSCP2 | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 24/34 | 99/180 (55.00%) | cf115497db | 9b483a6634 |
| SelfRegulationSCP2 | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 3/13 | 104/180 (57.78%) | cf115497db | 9b483a6634 |
| SelfRegulationSCP2 | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 98/180 (54.44%) | cf115497db | 9b483a6634 |
| SelfRegulationSCP2 | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 5/15 | 105/180 (58.33%) | cf115497db | 9b483a6634 |
| SpokenArabicDigits | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 2178/2199 (99.05%) | cf115497db | cfa451f262 |
| SpokenArabicDigits | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 2153/2199 (97.91%) | cf115497db | cfa451f262 |
| SpokenArabicDigits | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 2167/2199 (98.54%) | cf115497db | cfa451f262 |
| SpokenArabicDigits | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 4/14 | 2192/2199 (99.68%) | cf115497db | cfa451f262 |
| SpokenArabicDigits | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 32/42 | 2189/2199 (99.55%) | cf115497db | cfa451f262 |
| StandWalkJump | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 93/100 | 8/15 (53.33%) | cf115497db | 04ab5af380 |
| StandWalkJump | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 51/61 | 7/15 (46.67%) | cf115497db | 04ab5af380 |
| StandWalkJump | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 5/15 | 6/15 (40.00%) | cf115497db | 04ab5af380 |
| StandWalkJump | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 81/91 | 9/15 (60.00%) | cf115497db | 04ab5af380 |
| StandWalkJump | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 33/43 | 5/15 (33.33%) | cf115497db | 04ab5af380 |
| UWaveGestureLibrary | linoss_im | instant_no_feedback | 16/32/128 | 2021 | 16 | 5/15 | 284/320 (88.75%) | cf115497db | d84a96dd06 |
| UWaveGestureLibrary | lrc_real | instant_no_feedback | 16/32/128 | 2021 | 16 | 22/32 | 111/320 (34.69%) | cf115497db | d84a96dd06 |
| UWaveGestureLibrary | lru | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 260/320 (81.25%) | cf115497db | d84a96dd06 |
| UWaveGestureLibrary | mamba2 | instant_no_feedback | 16/32/128 | 2021 | 16 | 2/12 | 285/320 (89.06%) | cf115497db | d84a96dd06 |
| UWaveGestureLibrary | mamba3 | instant_no_feedback | 16/32/128 | 2021 | 16 | 1/11 | 287/320 (89.69%) | cf115497db | d84a96dd06 |
<!-- end design-279-instant -->
