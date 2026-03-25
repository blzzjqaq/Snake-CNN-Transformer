"""
dqn_agent.py
------------
DQN Agent 实现。

特性：
- 包含 online_net 与 target_net
- 使用 epsilon-greedy 选择动作
- 使用 ReplayBuffer 存储经验
- 使用 Huber loss (SmoothL1Loss) 做单步更新
- 支持 target network 定期同步
- 支持模型保存 / 加载

设计目标：
- 结构清晰，便于后续替换为 CNN / CNN+Transformer / Dueling 等网络
- 与 8x8 贪吃蛇环境直接兼容
- 同时支持两种状态输入：
    1. 单帧  [C, 8, 8]
    2. 序列  [T, C, 8, 8]
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Type

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .replay_buffer import ReplayBuffer


class DQNAgent:
    """标准 DQN Agent。"""

    def __init__(
        self,
        model_cls: Type[nn.Module],
        model_kwargs: Dict[str, Any],
        config: Dict[str, Any],
        device: Optional[str] = None,
    ):
        """
        初始化 DQNAgent。

        参数:
            model_cls   : Q 网络类，例如 CnnDQN / CnnTransformerDQN
            model_kwargs: 传给模型构造函数的参数字典
            config      : 训练超参数配置
            device      : 可选设备字符串，例如 "cpu" / "cuda"
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # 超参数
        self.gamma = float(config.get("gamma", 0.99))
        self.batch_size = int(config.get("batch_size", 64))
        self.lr = float(config.get("lr", 1e-3))
        self.buffer_size = int(config.get("buffer_size", 10000))
        self.target_update_freq = int(config.get("target_update_freq", 200))
        self.grad_clip = float(config.get("grad_clip", 10.0))

        # epsilon-greedy
        self.epsilon = float(config.get("epsilon_start", 1.0))
        self.epsilon_end = float(config.get("epsilon_end", 0.05))
        self.epsilon_decay = float(config.get("epsilon_decay", 0.995))

        # 网络
        self.online_net = model_cls(**model_kwargs).to(self.device)
        self.target_net = model_cls(**model_kwargs).to(self.device)
        self.sync_target()
        self.target_net.eval()

        # 优化器 & 损失
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss

        # 回放缓冲区
        self.replay_buffer = ReplayBuffer(capacity=self.buffer_size)

        # 训练计数器
        self.update_step = 0

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        使用 epsilon-greedy 选择动作。

        参数:
            state    : 单个状态，支持两种输入：
                       - 单帧  [C, H, W]
                       - 序列  [T, C, H, W]
            training : 是否处于训练模式；评估时可设为 False 关闭随机探索

        返回:
            action: int
        """
        if training and random.random() < self.epsilon:
            num_actions = self._infer_num_actions()
            return random.randrange(num_actions)

        state_tensor = self._prepare_state_tensor(state)
        with torch.no_grad():
            q_values = self.online_net(state_tensor)  # [1, num_actions]
        action = int(q_values.argmax(dim=1).item())
        return action

    def store_transition(
        self,
        state,
        action: int,
        reward: float,
        next_state,
        done: bool,
    ) -> None:
        """
        将一条 transition 存入经验回放缓冲区。

        支持的状态形状：
            - 单帧  [C, H, W]
            - 序列  [T, C, H, W]
        """
        self.replay_buffer.push(state, action, reward, next_state, done)

    def update(self) -> Optional[float]:
        """
        执行一次 DQN 参数更新。

        状态 batch 兼容两种形状：
            - 单帧 batch  : [B, C, H, W]
            - 序列 batch  : [B, T, C, H, W]

        返回:
            loss.item() : float
            若缓冲区样本不足，则返回 None
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # 兼容：
        # 单帧输入  -> states_t.shape      = [B, C, H, W]
        # 序列输入  -> states_t.shape      = [B, T, C, H, W]
        # 单帧输入  -> next_states_t.shape = [B, C, H, W]
        # 序列输入  -> next_states_t.shape = [B, T, C, H, W]

        # 当前 Q(s, a)
        q_values = self.online_net(states_t)                     # [B, num_actions]
        q_current = q_values.gather(1, actions_t)               # [B, 1]

        # 目标 Q 值
        with torch.no_grad():
            next_q_values = self.target_net(next_states_t)      # [B, num_actions]
            q_next = next_q_values.max(dim=1, keepdim=True)[0]  # [B, 1]
            q_target = rewards_t + self.gamma * q_next * (1.0 - dones_t)

        # Huber loss
        loss = self.loss_fn(q_current, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.update_step += 1
        if self.update_step % self.target_update_freq == 0:
            self.sync_target()

        # epsilon 衰减
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return float(loss.item())

    def sync_target(self) -> None:
        """将 online_net 参数同步到 target_net。"""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def save(self, path: str) -> None:
        """
        保存模型与训练状态。

        当前保存内容包括：
        - online_net
        - target_net
        - optimizer
        - epsilon
        - update_step
        """
        checkpoint = {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "update_step": self.update_step,
        }
        torch.save(checkpoint, path)

    def load(self, path: str, strict: bool = True) -> None:
        """
        加载模型与训练状态。

        兼容两种格式：
        1. 完整 checkpoint dict
        2. 仅 online_net 的 state_dict
        """
        checkpoint = torch.load(path, map_location=self.device)

        if isinstance(checkpoint, dict) and "online_net" in checkpoint:
            self.online_net.load_state_dict(checkpoint["online_net"], strict=strict)
            self.target_net.load_state_dict(checkpoint["target_net"], strict=strict)
            if "optimizer" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
            self.update_step = int(checkpoint.get("update_step", self.update_step))
        else:
            # 兼容旧格式：只保存了 online_net 参数
            self.online_net.load_state_dict(checkpoint, strict=strict)
            self.sync_target()

    def __len__(self) -> int:
        """返回回放缓冲区当前样本数。"""
        return len(self.replay_buffer)

    def _prepare_state_tensor(self, state: np.ndarray) -> torch.Tensor:
        """
        将单个状态整理成可直接送入网络的 batch tensor。

        支持：
            - 单帧  [C, H, W]    -> [1, C, H, W]
            - 序列  [T, C, H, W] -> [1, T, C, H, W]
        """
        state_array = np.asarray(state, dtype=np.float32)
        expected_shape = self._infer_state_shape()

        if state_array.shape != expected_shape:
            raise ValueError(
                f"Expected state shape {expected_shape}, got {state_array.shape}"
            )

        state_tensor = torch.as_tensor(state_array, dtype=torch.float32, device=self.device)
        return state_tensor.unsqueeze(0)

    def _infer_num_actions(self) -> int:
        """从网络输出层推断动作数，用于 epsilon 随机采样。"""
        dummy = torch.zeros(1, *self._infer_state_shape(), device=self.device)
        with torch.no_grad():
            return int(self.online_net(dummy).shape[1])

    def _infer_state_shape(self) -> tuple[int, ...]:
        """
        推断单个状态输入形状。

        返回：
            - 单帧模型:  (C, 8, 8)
            - 时序模型:  (T, C, 8, 8)
        """
        in_channels = getattr(self.online_net, "in_channels", 7)
        sequence_length = getattr(self.online_net, "sequence_length", None)

        if sequence_length is not None:
            return (sequence_length, in_channels, 8, 8)
        return (in_channels, 8, 8)

    # ------------------------------------------------------------------
    # 向后兼容别名
    # ------------------------------------------------------------------

    def store(self, state, action: int, reward: float, next_state, done: bool) -> None:
        """兼容旧接口，等价于 store_transition。"""
        self.store_transition(state, action, reward, next_state, done)

    def learn(self) -> Optional[float]:
        """兼容旧接口，等价于 update。"""
        return self.update()
