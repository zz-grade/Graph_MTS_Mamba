# 在此目录工作

- 先阅读 README.md 和 SYNC.md。修改模型、固定成员或训练协议时，把父版本、改动和判据写入 SYNC.md，随代码一起维护。不要把冻结实验当作联合训练结果。
- 保留每轮两次 TEST、第一次按准确率减 1e-5 倍批均损失选优、第二次报告、同分覆盖、patience=10 和满分停止。日志注明 TEST accuracy used for checkpoint selection。
- 小试跳过 BasicMotions，完整 UEA 30 集时保留。比较时核对骨干初值、子图、训练顺序和训练条件，差异单列。
- 每次更新实验进度使用本机唯一的任务短名，运行 sync_progress.py 维护 SYNC.md。不要覆盖别的机器的记录。不要提交数据、权重、个人身份信息和本机目录。
