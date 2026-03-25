"""
modules.py
----------
可复用的神经网络基础模块。
供 cnn_dqn.py 和 cnn_transformer_dqn.py 共享使用。
"""

import torch.nn as nn


class ConvBlock(nn.Module):
    """
    标准卷积块: Conv2d -> BatchNorm2d -> ReLU
    参数:
        in_ch  : 输入通道数
        out_ch : 输出通道数
        kernel_size: 卷积核大小（默认 3）
        padding    : 填充（默认 1，保持空间尺寸）
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class NoisyLinear(nn.Module):
    """
    Noisy Linear 层（用于 NoisyNet 探索策略）。
    TODO: 实现参数化噪声，替换 epsilon-greedy 探索。
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        # TODO: 初始化 mu 与 sigma 参数
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # TODO: 在推理时叠加采样噪声
        return self.linear(x)
