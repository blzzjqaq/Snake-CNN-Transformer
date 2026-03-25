"""
replay_buffer.py
----------------
DQN 经验回放缓冲区（Replay Buffer）。

功能：
- 固定容量存储 transition
- 支持 push / sample / __len__
- sample 返回 numpy batch，可直接转为 torch tensor

当前实现使用 `collections.deque`，结构简单、稳定，适合基础 DQN。
后续可在此基础上扩展：
- n-step replay
- prioritized experience replay (PER)
- multi-agent / recurrent replay
"""

from __future__ import annotations

import random
from collections import deque
from typing import Deque, List, Tuple

import numpy as np


Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class ReplayBuffer:
    """适用于 DQN 的固定容量经验回放缓冲区。"""

    def __init__(self, capacity: int = 10000):
        """
        初始化回放缓冲区。

        参数:
            capacity: 最大可存储的 transition 数量。
                      超出容量后，会自动丢弃最旧样本。
        """
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")

        self.capacity = capacity
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def push(
        self,
        state,
        action: int,
        reward: float,
        next_state,
        done: bool,
    ) -> None:
        """
        存入一条经验样本。

        参数:
            state      : 当前状态，通常为 shape=(C, H, W) 的 numpy array
            action     : 动作索引
            reward     : 标量奖励
            next_state : 下一时刻状态
            done       : 是否终止
        """
        transition: Transition = (
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
        )
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        随机采样一个 batch 的经验。

        参数:
            batch_size: 采样数量

        返回:
            states      : np.ndarray, dtype=float32
            actions     : np.ndarray, dtype=int64
            rewards     : np.ndarray, dtype=float32
            next_states : np.ndarray, dtype=float32
            dones       : np.ndarray, dtype=float32

        说明:
            返回结果可直接用于：
                torch.as_tensor(batch, dtype=...)
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Not enough samples in buffer: requested {batch_size}, available {len(self.buffer)}"
            )

        batch: List[Transition] = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_array = np.stack(states).astype(np.float32)
        actions_array = np.asarray(actions, dtype=np.int64)
        rewards_array = np.asarray(rewards, dtype=np.float32)
        next_states_array = np.stack(next_states).astype(np.float32)
        dones_array = np.asarray(dones, dtype=np.float32)

        return (
            states_array,
            actions_array,
            rewards_array,
            next_states_array,
            dones_array,
        )

    def __len__(self) -> int:
        """返回当前缓冲区中已存储的样本数量。"""
        return len(self.buffer)
