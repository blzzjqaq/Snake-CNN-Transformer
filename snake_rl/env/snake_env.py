"""
snake_env.py
------------
Gymnasium 风格的贪吃蛇强化学习环境。

该模块基于 `env.game_logic.SnakeGame` 封装出标准 RL 接口，
可直接用于 DQN / CNN / Transformer 等强化学习训练流程。

特性：
- 兼容 gymnasium.Env
- 相对动作空间：直行 / 左转 / 右转
- 多通道 8x8 棋盘观测
- 支持 max_steps_without_food 截断机制
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game_logic import SnakeGame
from .render import SnakeRenderer


class SnakeEnv(gym.Env):
    """8x8 贪吃蛇 Gymnasium 环境。"""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        width: int = 8,
        height: int = 8,
        render_mode: Optional[str] = None,
        max_steps_without_food: int = 100,
        reward_eat: float = 10.0,
        reward_die: float = -12.0,
        reward_step: float = -0.02,
        reward_closer: float = 0.05,
        reward_farther: float = -0.05,
        reward_truncated: float = -1.0,
    ):
        """
        初始化环境。

        参数:
            width  : 地图宽度，默认 8
            height : 地图高度，默认 8
            render_mode : 渲染模式，支持 None / "human" / "rgb_array"
            max_steps_without_food : 连续多少步未吃到食物则截断 episode
            reward_eat  : 吃到食物奖励
            reward_die  : 撞墙或撞到自己时的惩罚
            reward_step : 普通移动的每步奖励
            reward_closer : 朝食物更近时的 shaping 奖励
            reward_farther : 远离食物时的 shaping 惩罚
            reward_truncated : 长时间未吃到食物被截断时的惩罚
        """
        super().__init__()

        self.width = width
        self.height = height
        self.render_mode = render_mode
        self.max_steps_without_food = max_steps_without_food

        # 奖励配置
        self.reward_eat = float(reward_eat)
        self.reward_die = float(reward_die)
        self.reward_step = float(reward_step)
        self.reward_closer = float(reward_closer)
        self.reward_farther = float(reward_farther)
        self.reward_truncated = float(reward_truncated)

        # 动作空间：0=直行，1=左转，2=右转
        self.action_space = spaces.Discrete(3)

        # 观测空间：7 个通道
        # channel 0: 蛇头
        # channel 1: 蛇身（不含头）
        # channel 2: 食物
        # channel 3: 当前方向=up（整张图 one-hot 广播）
        # channel 4: 当前方向=down（整张图 one-hot 广播）
        # channel 5: 当前方向=left（整张图 one-hot 广播）
        # channel 6: 当前方向=right（整张图 one-hot 广播）
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(7, self.height, self.width),
            dtype=np.float32,
        )

        self.game = SnakeGame(
            width=self.width,
            height=self.height,
            reward_eat=self.reward_eat,
            reward_die=self.reward_die,
            reward_step=self.reward_step,
        )
        self.renderer = SnakeRenderer(width=self.width, height=self.height) if render_mode == "human" else None

        # 连续未吃到食物的步数计数器，用于 truncated 控制
        self.steps_without_food = 0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境。

        输入:
            seed    : 随机种子
            options : 预留扩展参数

        输出:
            obs  : 多通道棋盘张量，shape=(4, H, W)
            info : 当前状态相关的附加信息
        """
        super().reset(seed=seed)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.game.reset()
        self.steps_without_food = 0

        obs = self._get_obs()
        info = {
            "score": self.game.score,
            "steps": self.game.steps,
            "snake_length": len(self.game.snake),
            "direction": self.game.direction,
            "food": self.game.food,
        }
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        执行一步环境交互。

        输入:
            action : int
                0 -> 直行
                1 -> 左转
                2 -> 右转

        输出:
            obs        : 多通道棋盘张量
            reward     : 奖励值
            terminated : 是否因死亡而终止
            truncated  : 是否因超出未进食步数限制而截断
            info       : 统计信息与调试字段
        """
        prev_head = self.game.snake[0]
        prev_food = self.game.food
        prev_distance = None
        if prev_food is not None:
            prev_distance = abs(prev_head[0] - prev_food[0]) + abs(prev_head[1] - prev_food[1])

        reward, done, info = self.game.step(action)

        ate_food = bool(info.get("ate_food", False))
        if ate_food:
            self.steps_without_food = 0
        else:
            self.steps_without_food += 1

        terminated = done
        truncated = (not terminated) and (self.steps_without_food >= self.max_steps_without_food)

        if not terminated and not ate_food and prev_food is not None and prev_distance is not None:
            new_head = self.game.snake[0]
            new_distance = abs(new_head[0] - prev_food[0]) + abs(new_head[1] - prev_food[1])
            if new_distance < prev_distance:
                reward += self.reward_closer
            elif new_distance > prev_distance:
                reward += self.reward_farther

        if truncated:
            reward += self.reward_truncated

        obs = self._get_obs()

        info = {
            **info,
            "steps_without_food": self.steps_without_food,
            "max_steps_without_food": self.max_steps_without_food,
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        """
        渲染当前状态。

        - render_mode="human" 时：绘制窗口并返回 None
        - render_mode="rgb_array" 时：返回 RGB 数组
        - render_mode=None 时：返回 None
        """
        state = self.game.get_state()

        if self.render_mode == "human":
            if self.renderer is None:
                self.renderer = SnakeRenderer(width=self.width, height=self.height)
            self.renderer.render(self.game)
            return None

        if self.render_mode == "rgb_array":
            return self._render_rgb_array()

        return None

    def close(self):
        """释放渲染资源。"""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _get_obs(self) -> np.ndarray:
        """
        将当前游戏状态编码为多通道棋盘张量。

        通道定义:
            0: 蛇头
            1: 蛇身（不含头）
            2: 食物
            3: 当前方向为 up 的 one-hot 广播图
            4: 当前方向为 down 的 one-hot 广播图
            5: 当前方向为 left 的 one-hot 广播图
            6: 当前方向为 right 的 one-hot 广播图

        返回:
            obs: np.ndarray, shape=(7, H, W), dtype=np.float32
        """
        obs = np.zeros((7, self.height, self.width), dtype=np.float32)

        # channel 0: 蛇头
        head_row, head_col = self.game.snake[0]
        obs[0, head_row, head_col] = 1.0

        # channel 1: 蛇身（不含头）
        for row, col in self.game.snake[1:]:
            obs[1, row, col] = 1.0

        # channel 2: 食物
        if self.game.food is not None:
            food_row, food_col = self.game.food
            obs[2, food_row, food_col] = 1.0

        # channel 3-6: 当前方向 one-hot 广播
        direction_channel_map = {
            "up": 3,
            "down": 4,
            "left": 5,
            "right": 6,
        }
        direction_channel = direction_channel_map[self.game.direction]
        obs[direction_channel, :, :] = 1.0

        return obs

    def _render_rgb_array(self) -> np.ndarray:
        """
        使用 numpy 构建简易 RGB 棋盘图像。

        返回:
            rgb: np.ndarray, shape=(H, W, 3), dtype=uint8
        """
        rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # 背景
        rgb[:, :, :] = np.array([20, 20, 30], dtype=np.uint8)

        # 食物
        if self.game.food is not None:
            food_row, food_col = self.game.food
            rgb[food_row, food_col] = np.array([220, 80, 80], dtype=np.uint8)

        # 蛇身
        for row, col in self.game.snake[1:]:
            rgb[row, col] = np.array([60, 170, 90], dtype=np.uint8)

        # 蛇头
        head_row, head_col = self.game.snake[0]
        rgb[head_row, head_col] = np.array([100, 240, 130], dtype=np.uint8)

        return rgb
