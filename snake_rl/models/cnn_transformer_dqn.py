"""
cnn_transformer_dqn.py
----------------------
适用于 8x8 贪吃蛇的 CNN + Transformer DQN 网络。

设计目标：
- 输入:  [B, T, C, 8, 8]
- 每帧通过共享 CNN 编码为 feature vector
- 沿时间维使用 TransformerEncoder 建模序列信息
- 输出:  [B, num_actions]
- 模型轻量，适合小地图 RL 任务
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .modules import ConvBlock


class PositionalEncoding(nn.Module):
    """可学习的时间位置编码。"""

    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.embedding, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入:
            x: [B, T, d_model]
        输出:
            x: [B, T, d_model]
        """
        t = x.size(1)
        return x + self.embedding[:, :t, :]


class CnnTransformerDQN(nn.Module):
    """共享 CNN + Temporal Transformer 的轻量级 DQN 网络。"""

    def __init__(
        self,
        in_channels: int = 7,
        num_actions: int = 3,
        sequence_length: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.0,
        pooling: str = "last",
    ):
        """
        参数:
            in_channels     : 单帧输入通道数
            num_actions     : 动作数
            sequence_length : 输入时间窗口长度 T
            d_model         : Transformer 隐表示维度
            nhead           : 多头注意力头数
            num_layers      : TransformerEncoder 层数
            dim_feedforward : Transformer FFN 隐层维度
            dropout         : dropout 概率
            pooling         : 时序聚合方式，支持 "last" 或 "mean"
        """
        super().__init__()

        if pooling not in {"last", "mean"}:
            raise ValueError(f"pooling must be 'last' or 'mean', got {pooling}")

        self.in_channels = in_channels
        self.num_actions = num_actions
        self.sequence_length = sequence_length
        self.d_model = d_model
        self.pooling = pooling

        # 共享 CNN 编码器
        # 单帧输入 : [B*T, C, 8, 8]
        # 单帧输出 : [B*T, 64, 8, 8]
        self.frame_encoder = nn.Sequential(
            ConvBlock(in_channels, 32, kernel_size=3, padding=1),
            ConvBlock(32, 64, kernel_size=3, padding=1),
            ConvBlock(64, 64, kernel_size=3, padding=1),
        )

        # 将单帧 CNN 特征映射成一个 feature vector
        # [B*T, 64, 8, 8] -> [B*T, d_model]
        self.frame_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, d_model),
            nn.ReLU(inplace=True),
        )

        # 时间位置编码
        self.temporal_pos_encoding = PositionalEncoding(
            max_len=sequence_length,
            d_model=d_model,
        )

        # Transformer 沿时间维建模
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Q-value 头
        # [B, d_model] -> [B, num_actions]
        self.q_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        输入:
            x: [B, T, C, 8, 8]

        处理流程:
            1. reshape 成 [B*T, C, 8, 8]
            2. 每帧共享 CNN 编码 -> [B*T, 64, 8, 8]
            3. 投影成 feature vector -> [B*T, d_model]
            4. reshape 回时间序列 -> [B, T, d_model]
            5. 加时间位置编码 -> [B, T, d_model]
            6. TransformerEncoder -> [B, T, d_model]
            7. 时间池化 -> [B, d_model]
            8. Q 头输出 -> [B, num_actions]

        输出:
            q_values: [B, num_actions]
        """
        # x: [B, T, C, 8, 8]
        b, t, c, h, w = x.shape

        # [B, T, C, 8, 8] -> [B*T, C, 8, 8]
        frames = x.view(b * t, c, h, w)

        # [B*T, C, 8, 8] -> [B*T, 64, 8, 8]
        frame_features = self.frame_encoder(frames)

        # [B*T, 64, 8, 8] -> [B*T, d_model]
        frame_vectors = self.frame_projection(frame_features)

        # [B*T, d_model] -> [B, T, d_model]
        sequence = frame_vectors.view(b, t, self.d_model)

        # [B, T, d_model] -> [B, T, d_model]
        sequence = self.temporal_pos_encoding(sequence)

        # [B, T, d_model] -> [B, T, d_model]
        encoded = self.transformer(sequence)

        # 时间池化
        if self.pooling == "last":
            # [B, T, d_model] -> [B, d_model]
            pooled = encoded[:, -1, :]
        else:
            # [B, T, d_model] -> [B, d_model]
            pooled = encoded.mean(dim=1)

        # [B, d_model] -> [B, num_actions]
        q_values = self.q_head(pooled)
        return q_values
