"""
test_model.py
-------------
针对 CnnDQN 与 CnnTransformerDQN 的单元测试。
验证网络前向传播输出形状正确，无运行时错误。
"""

import torch
import pytest
from snake_rl.models.cnn_dqn import CnnDQN
from snake_rl.models.cnn_transformer_dqn import CnnTransformerDQN

BATCH = 4
IN_CH = 3
H, W = 8, 8
NUM_ACTIONS = 4


class TestCnnDQN:
    def setup_method(self):
        self.model = CnnDQN(in_channels=IN_CH, num_actions=NUM_ACTIONS)
        self.model.eval()

    def test_output_shape(self):
        x = torch.zeros(BATCH, IN_CH, H, W)
        with torch.no_grad():
            out = self.model(x)
        assert out.shape == (BATCH, NUM_ACTIONS), \
            f"期望输出形状 ({BATCH}, {NUM_ACTIONS})，实际得到 {out.shape}"

    def test_output_finite(self):
        x = torch.rand(BATCH, IN_CH, H, W)
        with torch.no_grad():
            out = self.model(x)
        assert torch.isfinite(out).all(), "输出中不应包含 NaN 或 Inf"

    def test_different_inputs_different_outputs(self):
        x1 = torch.zeros(1, IN_CH, H, W)
        x2 = torch.ones(1, IN_CH, H, W)
        with torch.no_grad():
            o1, o2 = self.model(x1), self.model(x2)
        assert not torch.allclose(o1, o2), "不同输入应产生不同的 Q 值"


class TestCnnTransformerDQN:
    def setup_method(self):
        self.sequence_length = 3
        self.model = CnnTransformerDQN(
            in_channels=IN_CH,
            num_actions=NUM_ACTIONS,
            sequence_length=self.sequence_length,
            d_model=64,
            nhead=4,
            num_layers=2,
        )
        self.model.eval()

    def test_output_shape(self):
        x = torch.zeros(BATCH, self.sequence_length, IN_CH, H, W)
        with torch.no_grad():
            out = self.model(x)
        assert out.shape == (BATCH, NUM_ACTIONS), \
            f"期望输出形状 ({BATCH}, {NUM_ACTIONS})，实际得到 {out.shape}"

    def test_output_finite(self):
        x = torch.rand(BATCH, self.sequence_length, IN_CH, H, W)
        with torch.no_grad():
            out = self.model(x)
        assert torch.isfinite(out).all(), "输出中不应包含 NaN 或 Inf"
