"""
game_logic.py
-------------
贪吃蛇游戏的核心逻辑层。
该模块提供一个纯 Python 的 `SnakeGame` 类，不依赖 gymnasium，
负责管理蛇的移动、食物生成、碰撞检测、奖励计算等基础行为。

设计要点：
- 地图默认 8x8，但保留 width / height 参数，便于后续扩展。
- 蛇使用坐标列表表示，蛇头始终位于列表第一个元素。
- 动作采用相对动作：
    0 -> 直行
    1 -> 左转
    2 -> 右转
- 当前方向使用字符串表示："up" / "down" / "left" / "right"
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

Position = Tuple[int, int]

# 方向向量定义
DIRECTION_VECTORS = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}

# 左转 / 右转方向映射
LEFT_TURN = {
    "up": "left",
    "left": "down",
    "down": "right",
    "right": "up",
}

RIGHT_TURN = {
    "up": "right",
    "right": "down",
    "down": "left",
    "left": "up",
}


class SnakeGame:
    """纯 Python 的贪吃蛇核心逻辑类。"""

    def __init__(
        self,
        width: int = 8,
        height: int = 8,
        reward_eat: float = 10.0,
        reward_die: float = -10.0,
        reward_step: float = -0.01,
    ):
        """
        初始化游戏对象。

        参数:
            width  : 地图宽度，默认 8
            height : 地图高度，默认 8
            reward_eat  : 吃到食物奖励
            reward_die  : 撞墙或撞到自己时的惩罚
            reward_step : 普通移动的每步奖励
        """
        self.width = width
        self.height = height
        self.reward_eat = float(reward_eat)
        self.reward_die = float(reward_die)
        self.reward_step = float(reward_step)

        # 以下字段会在 reset() 中初始化
        self.snake: List[Position] = []
        self.direction: str = "right"
        self.food: Optional[Position] = None
        self.score: int = 0
        self.steps: int = 0

        self.reset()

    def reset(self) -> Dict[str, object]:
        """
        重置游戏状态。

        返回:
            dict: 当前初始状态信息，便于调用方在环境层进一步编码为张量。
        """
        center_row = self.height // 2
        center_col = self.width // 2

        # 蛇头在第一个元素，默认朝右
        self.snake = [
            (center_row, center_col),
            (center_row, center_col - 1),
        ]
        self.direction = "right"
        self.score = 0
        self.steps = 0
        self.food = None
        self._spawn_food()

        return self.get_state()

    def step(self, action: int) -> Tuple[float, bool, Dict[str, object]]:
        """
        执行一步相对动作。

        参数:
            action:
                0 -> 直行
                1 -> 左转
                2 -> 右转

        返回:
            reward : float
                当前动作产生的奖励。
            done : bool
                是否结束（撞墙或撞到自己）。
            info : dict
                包含调试和统计信息，如 score / steps / food / snake_length 等。
        """
        self.steps += 1
        self._update_direction(action)

        head_row, head_col = self.snake[0]
        move_row, move_col = DIRECTION_VECTORS[self.direction]
        new_head = (head_row + move_row, head_col + move_col)

        # 判断是否吃到食物
        ate_food = new_head == self.food

        # 对于普通移动，尾巴会移走，因此允许新头落在“当前尾巴位置”上
        # 对于吃到食物，尾巴不会移走，因此整个蛇身都视为碰撞体。
        body_to_check = self.snake if ate_food else self.snake[:-1]
        if self._is_collision(new_head, body=body_to_check):
            reward = self.reward_die
            done = True
            info = {
                "score": self.score,
                "steps": self.steps,
                "snake_length": len(self.snake),
                "food": self.food,
                "direction": self.direction,
                "ate_food": False,
            }
            return reward, done, info

        # 将新头插入到蛇列表最前面
        self.snake.insert(0, new_head)

        if ate_food:
            # 吃到食物：不移除尾巴，蛇身自然增长
            self.score += 1
            reward = self.reward_eat
            self._spawn_food()
        else:
            # 普通移动：移除尾巴，长度不变
            self.snake.pop()
            reward = self.reward_step

        done = False
        info = {
            "score": self.score,
            "steps": self.steps,
            "snake_length": len(self.snake),
            "food": self.food,
            "direction": self.direction,
            "ate_food": ate_food,
        }
        return reward, done, info

    def _spawn_food(self) -> None:
        """
        在当前空白位置随机生成食物。

        若地图已被蛇占满，则 food 设为 None。
        """
        empty_cells = [
            (row, col)
            for row in range(self.height)
            for col in range(self.width)
            if (row, col) not in self.snake
        ]

        if not empty_cells:
            self.food = None
            return

        self.food = random.choice(empty_cells)

    def _is_collision(self, pos: Position, body: Optional[List[Position]] = None) -> bool:
        """
        检查某个位置是否发生碰撞。

        参数:
            pos  : 待检测位置 (row, col)
            body : 用于自碰撞检测的蛇身列表；若不传，则默认使用当前完整蛇身。

        返回:
            bool: True 表示碰撞，False 表示安全。
        """
        row, col = pos

        # 墙体碰撞
        if row < 0 or row >= self.height or col < 0 or col >= self.width:
            return True

        # 蛇身碰撞
        body = self.snake if body is None else body
        return pos in body

    def _update_direction(self, action: int) -> None:
        """
        根据相对动作更新当前方向。

        参数:
            action:
                0 -> 保持当前方向不变
                1 -> 左转
                2 -> 右转

        异常:
            ValueError: 当 action 不在 {0, 1, 2} 中时抛出。
        """
        if action == 0:
            return
        if action == 1:
            self.direction = LEFT_TURN[self.direction]
            return
        if action == 2:
            self.direction = RIGHT_TURN[self.direction]
            return

        raise ValueError(f"Invalid action: {action}. Expected one of [0, 1, 2].")

    def get_state(self) -> Dict[str, object]:
        """
        返回当前游戏状态字典。

        该方法便于上层环境将状态进一步编码为多通道张量，
        或供渲染模块直接读取。
        """
        return {
            "width": self.width,
            "height": self.height,
            "snake": list(self.snake),
            "food": self.food,
            "direction": self.direction,
            "score": self.score,
            "steps": self.steps,
        }


# 向后兼容别名：如果上层代码仍引用 GameLogic，可继续工作。
GameLogic = SnakeGame
