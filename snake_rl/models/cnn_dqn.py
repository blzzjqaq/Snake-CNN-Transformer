"""
cnn_dqn.py
----------
适用于 8x8 多通道棋盘输入的 CNN DQN 网络。

设计目标：
- 输入:  shape = [B, C, 8, 8]
- 输出:  shape = [B, num_actions]
- 使用轻量级卷积骨干 + MLP 头
- 参数量适中，适合小地图强化学习任务
- 可选支持 Dueling DQN 结构
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .modules import ConvBlock


class CnnDQN(nn.Module):
    """适用于 8x8 棋盘输入的轻量级 CNN DQN 网络。"""

    def __init__(
        self,
        in_channels: int = 7,
        num_actions: int = 3,
        hidden_dim: int = 128,
        dueling: bool = False,
    ):
        """
        初始化网络。

        参数:
            in_channels : 输入通道数，例如 7（蛇头/蛇身/食物/方向 one-hot）
            num_actions : 动作数，例如 3（直行/左转/右转）
            hidden_dim  : MLP 隐层维度
            dueling     : 是否启用 Dueling DQN 结构
        """
        super().__init__()

        self.in_channels = in_channels
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.dueling = dueling

        # 轻量级 CNN 特征提取器
        # 输入 : [B, C, 8, 8]
        # 输出 : [B, 64, 8, 8]
        self.features = nn.Sequential(
            ConvBlock(in_channels, 32, kernel_size=3, padding=1),
            ConvBlock(32, 64, kernel_size=3, padding=1),
            ConvBlock(64, 64, kernel_size=3, padding=1),
        )

        feature_dim = 64 * 8 * 8

        # 共享 MLP 主干
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        if self.dueling:
            # Dueling DQN:
            # Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)
            self.value_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, 1),
            )
            self.advantage_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, num_actions),
            )
        else:
            self.q_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, num_actions),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        输入:
            x: torch.Tensor, shape = [B, C, 8, 8]

        输出:
            q_values: torch.Tensor, shape = [B, num_actions]
        """
        feat = self.features(x)      # [B, 64, 8, 8]
        hidden = self.mlp(feat)      # [B, hidden_dim]

        if self.dueling:
            value = self.value_head(hidden)              # [B, 1]
            advantage = self.advantage_head(hidden)      # [B, num_actions]
            q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
            return q_values

        q_values = self.q_head(hidden)                   # [B, num_actions]
        return q_values
