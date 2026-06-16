import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBranch(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, kernel_size, dropout):
        super().__init__()
        padding = kernel_size // 2

        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size,
                      padding=padding, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=1, padding=1),
            nn.Dropout(dropout),

            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size,
                      padding=padding, bias=False),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),

            nn.Conv1d(hidden_dim * 2, out_dim, kernel_size,
                      padding=padding, bias=False),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class MultiScaleConcatCNN(nn.Module):
    def __init__(
        self,
        input_channels,
        num_hidden,
        out_dim,
        target_length,
        kernel_sizes=(1, 3, 5, 7, 9),
        dropout=0.2,
        gate_hidden=128,
    ):
        super().__init__()

        self.kernel_sizes = kernel_sizes
        self.target_length = target_length

        self.branches = nn.ModuleList([
            ConvBranch(
                input_channels,
                num_hidden,
                out_dim,
                kernel_size,
                dropout,
            )
            for kernel_size in kernel_sizes
        ])

        # 根据五个分支的整体特征生成每个样本的五个权重
        self.weight_mlp = nn.Sequential(
            nn.Linear(len(kernel_sizes) * out_dim, gate_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, len(kernel_sizes)),
        )

        self.last_weights = None

    def align_length(self, x):
        length = x.size(-1)

        if length > self.target_length:
            start = (length - self.target_length) // 2
            return x[..., start:start + self.target_length]

        if length < self.target_length:
            total = self.target_length - length
            return F.pad(
                x,
                (total // 2, total - total // 2),
                mode="replicate",
            )

        return x

    def forward(self, x):
        outputs = [
            self.align_length(branch(x))
            for branch in self.branches
        ]

        # [B, 5, H, L]
        stacked = torch.stack(outputs, dim=1)

        # [B, 5H]
        descriptor = stacked.mean(dim=-1).flatten(start_dim=1)

        # 每个样本具有不同的分支权重：[B, 5]
        weights = torch.softmax(
            self.weight_mlp(descriptor),
            dim=1,
        )
        self.last_weights = weights.detach()

        # 加权但不求和，保留每个卷积分支
        weighted = stacked * weights[:, :, None, None]

        # [B, 5, H, L] → [B, 5H, L]
        return weighted.flatten(start_dim=1, end_dim=2)