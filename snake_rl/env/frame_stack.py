"""
frame_stack.py
--------------
为 SnakeEnv 提供时间维帧堆叠功能。

设计目标：
- 不修改 SnakeEnv 核心逻辑
- 在环境外层维护最近 T 帧 observation
- reset 时用初始帧填满整个时间窗口
- step 后滚动更新帧队列
- 输出 shape 为 [T, C, H, W]

适用场景：
- CNN + Transformer + DQN
- 需要短时历史信息的时序决策模型
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FrameStackWrapper(gym.Wrapper):
    """为单帧观测环境提供最近 T 帧堆叠。"""

    def __init__(self, env: gym.Env, num_frames: int = 4):
        """
        初始化帧堆叠包装器。

        参数:
            env        : 原始环境，要求 observation shape 为 [C, H, W]
            num_frames : 堆叠帧数 T
        """
        super().__init__(env)

        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")

        self.num_frames = num_frames
        self.frames: Deque[np.ndarray] = deque(maxlen=num_frames)

        obs_space = env.observation_space
        if not isinstance(obs_space, spaces.Box):
            raise TypeError("FrameStackWrapper only supports gymnasium.spaces.Box observation_space")
        if len(obs_space.shape) != 3:
            raise ValueError(
                "FrameStackWrapper expects observation shape [C, H, W], "
                f"got {obs_space.shape}"
            )

        c, h, w = obs_space.shape
        self.single_frame_shape = (c, h, w)

        self.observation_space = spaces.Box(
            low=float(obs_space.low.min()),
            high=float(obs_space.high.max()),
            shape=(num_frames, c, h, w),
            dtype=obs_space.dtype,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境，并用初始帧填满整个帧队列。

        输出:
            stacked_obs : np.ndarray, shape = [T, C, H, W]
            info        : 原始环境 info
        """
        obs, info = self.env.reset(seed=seed, options=options)
        obs = self._format_frame(obs)

        self.frames.clear()
        for _ in range(self.num_frames):
            self.frames.append(obs.copy())

        stacked_obs = self._get_stacked_obs()
        return stacked_obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        执行动作，并将新观测压入帧队列。

        输出:
            stacked_obs : np.ndarray, shape = [T, C, H, W]
            reward      : float
            terminated  : bool
            truncated   : bool
            info        : dict
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = self._format_frame(obs)
        self.frames.append(obs)
        stacked_obs = self._get_stacked_obs()
        return stacked_obs, reward, terminated, truncated, info

    def _format_frame(self, obs: np.ndarray) -> np.ndarray:
        """校验并规范单帧 observation。"""
        obs = np.asarray(obs, dtype=self.observation_space.dtype)
        if obs.shape != self.single_frame_shape:
            raise ValueError(
                f"Expected single frame shape {self.single_frame_shape}, got {obs.shape}"
            )
        return obs

    def _get_stacked_obs(self) -> np.ndarray:
        """将当前队列中的 T 帧堆叠为 [T, C, H, W]。"""
        if len(self.frames) != self.num_frames:
            raise RuntimeError(
                f"Frame buffer is not full: expected {self.num_frames}, got {len(self.frames)}"
            )
        return np.stack(list(self.frames), axis=0)
