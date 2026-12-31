# 271-135 · 每个接收变量逐时学习入边数

[实现](block.py) · [示例](example.py) · [结构测试](test_s271_135.py) · [父版 134](../s271_134/README.md)

分支 `codex/s271-135` 基于 `codex/s271-134` 的 `97f03e0`。切换到该分支，保留相邻的 s271_134、s271_106、s271_91、s271_77b、s271_76_base 目录。新模型按需导入，原入口不变。交付内容为结构、接入示例和检查，不含数据、权重或训练队列。

## 从仓库根目录检查

使用装有 PyTorch、NumPy 和 pytest 的 Python 环境。三种任务均使用合成输入和简化主干，不启动训练。

~~~bash
python -B -m joint_ssm_273.s271_135.example
python -B -m pytest -q -p no:cacheprovider joint_ssm_273/s271_135 joint_ssm_273/s271_134 joint_ssm_273/s271_106/test_s271_102.py
~~~

在 joint_ssm_273 内也可执行 `python -B -m s271_135.example`。

## 接入已有主干

~~~python
from joint_ssm_273.s271_135 import S271135, classification_prior

# train_x [B,T,N]，lengths 为各条 TRAIN 序列的有效长度
rho = classification_prior(train_x, lengths, scale=24)
net = S271135(core, rho, task="classification", seed=2021).to(device)
logits = net(x, valid)
route, paths = net.inspect_graph(x, valid)
degree = route.degree            # [B,T,N]，每个接收变量实际选择的入边数
weights = route.weights          # [B,T,接收者,发送者]
~~~

135 默认分类，无 k 参数。分类先验逐样本计算有符号 DCCA 后平均，右侧填充不计，有效长度至少为 scale。连续训练序列可用同包的 `dcca_prior(train_series, scale=24)`，输入为 [T,N]。变量顺序与先验两轴一致。分类、重构、预测分别传 classification、reconstruction、forecast，core 接口同 [134](../s271_134/README.md)。加载权重须匹配结构、任务及变量数。

## 135 相对 134 的改动

1. **谁排在前面**。保留 134 的 DCCA 固定先验和逐时学习的边分数。用当前接收键与上一时刻发送状态打分，屏蔽自环。
2. **一共选几条**。32 维接收键与所有非自身候选交互的 32 维均值拼接，共享 64→16→N 网络给出 0 至 N−1 的数量分数。候选交互为发送状态与接收键逐通道相乘。数量网络只看均值和接收键，未引入逐边修正。训练和推理都取最高分对应的整数 d。首个有效时刻及无效位置强制为 0。
3. **选中的边有多强**。移除 134 的空选分数及 Sparsemax。按原分数取前 d 条，非空时仅在入选边内做 Softmax，总权重为 1。空选时真实边权重为 0，两类图状态保持，不产生图增量。route.logits 无额外空选列，route.unused 为二值标志。135 同时改变了数量决策和权重归一化。

同一组入边控制当前消息、搭档记忆的读写及入边组递推。继续沿用 134 的成员增量回写，逐时加入 SSM 输入。paths.partner_state 和 paths.group_state 给出记忆状态。relation_states 只返回高层读出，空选时该读出为零。

数量决策使用各前缀归一化权重的概率期望传递代理梯度，边评分使用全部非自身候选的 Softmax 代理。图输出投影初值为零，投影开始更新后任务损失才可传到数量网络。无需边数标签。保留全候选打分与排序，显存仍随变量数平方增长。
