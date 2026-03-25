"""
test_env.py
-----------
针对 8x8 贪吃蛇环境的 pytest 单元测试。

覆盖内容：
1. reset 后蛇和食物位置合法
2. step 后蛇会移动
3. 吃到食物后长度增加
4. 撞墙会 done
5. 撞自己会 done
6. observation shape 正确
7. action_space 和 observation_space 定义正确
"""

import numpy as np
import pytest
from gymnasium import spaces

from snake_rl.env.game_logic import SnakeGame
from snake_rl.env.snake_env import SnakeEnv


class TestSnakeGame:
    """测试纯 Python 游戏逻辑类 SnakeGame。"""

    def test_reset_positions_are_valid(self):
        """reset 后蛇和食物都应位于棋盘内，且食物不能生成在蛇身上。"""
        game = SnakeGame(width=8, height=8)
        state = game.reset()

        assert len(game.snake) >= 2
        assert game.food is not None

        for row, col in game.snake:
            assert 0 <= row < game.height
            assert 0 <= col < game.width

        food_row, food_col = game.food
        assert 0 <= food_row < game.height
        assert 0 <= food_col < game.width
        assert game.food not in game.snake

        assert state["snake"] == game.snake
        assert state["food"] == game.food

    def test_step_moves_snake(self):
        """执行一步后，蛇头位置应发生变化。"""
        game = SnakeGame(width=8, height=8)
        game.reset()

        old_head = game.snake[0]
        reward, done, info = game.step(0)  # 直行
        new_head = game.snake[0]

        assert new_head != old_head
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_eating_food_increases_length(self):
        """当蛇头下一步正好吃到食物时，长度应增加且奖励为 +10。"""
        game = SnakeGame(width=8, height=8)
        game.reset()

        # 默认初始方向为 right，将食物放在蛇头正前方
        head_row, head_col = game.snake[0]
        game.direction = "right"
        game.food = (head_row, head_col + 1)

        old_length = len(game.snake)
        old_score = game.score

        reward, done, info = game.step(0)  # 直行吃食物

        assert done is False
        assert reward == 10.0
        assert len(game.snake) == old_length + 1
        assert game.score == old_score + 1
        assert info["ate_food"] is True

    def test_wall_collision_returns_done(self):
        """蛇头越界时应判定 done=True，奖励为 -10。"""
        game = SnakeGame(width=8, height=8)
        game.reset()

        # 将蛇放在最上边并朝上，下一步会撞墙
        game.snake = [(0, 4), (1, 4)]
        game.direction = "up"
        game.food = (7, 7)

        reward, done, info = game.step(0)

        assert done is True
        assert reward == -12.0
        assert info["ate_food"] is False

    def test_self_collision_returns_done(self):
        """蛇头撞到自己时应判定 done=True。"""
        game = SnakeGame(width=8, height=8)
        game.reset()

        # 构造一个 U 形，当前向上，左转后会撞到自身
        game.snake = [
            (3, 3),
            (3, 2),
            (4, 2),
            (4, 3),
            (4, 4),
            (3, 4),
            (2, 4),
            (2, 3),
        ]
        game.direction = "up"
        game.food = (0, 0)

        reward, done, info = game.step(1)  # 左转 -> left，撞到 (3, 2)

        assert done is True
        assert reward == -12.0
        assert info["ate_food"] is False


class TestSnakeEnv:
    """测试 Gymnasium 风格环境封装 SnakeEnv。"""

    def setup_method(self):
        self.env = SnakeEnv(width=8, height=8, max_steps_without_food=10)

    def teardown_method(self):
        self.env.close()

    def test_observation_shape_is_correct(self):
        """reset 返回的 observation 形状应为 (7, 8, 8)。"""
        obs, info = self.env.reset(seed=42)

        assert isinstance(obs, np.ndarray)
        assert obs.shape == (7, 8, 8)
        assert obs.dtype == np.float32
        assert isinstance(info, dict)

    def test_action_and_observation_space_are_correct(self):
        """action_space 和 observation_space 定义应与环境设计一致。"""
        assert isinstance(self.env.action_space, spaces.Discrete)
        assert self.env.action_space.n == 3

        assert isinstance(self.env.observation_space, spaces.Box)
        assert self.env.observation_space.shape == (7, 8, 8)
        assert self.env.observation_space.dtype == np.float32

        obs, _ = self.env.reset(seed=123)
        assert self.env.observation_space.contains(obs)

    def test_reset_snake_and_food_positions_are_valid(self):
        """环境 reset 后，底层游戏的蛇和食物位置应合法。"""
        obs, info = self.env.reset(seed=7)

        assert obs.shape == (7, 8, 8)
        assert self.env.game.food is not None
        assert self.env.game.food not in self.env.game.snake

        for row, col in self.env.game.snake:
            assert 0 <= row < self.env.height
            assert 0 <= col < self.env.width

        food_row, food_col = self.env.game.food
        assert 0 <= food_row < self.env.height
        assert 0 <= food_col < self.env.width

    def test_step_moves_snake(self):
        """环境 step 后，蛇头应移动，且返回五元组语义正确。"""
        self.env.reset(seed=1)
        old_head = self.env.game.snake[0]

        obs, reward, terminated, truncated, info = self.env.step(0)
        new_head = self.env.game.snake[0]

        assert new_head != old_head
        assert obs.shape == (7, 8, 8)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_eating_food_increases_length(self):
        """在环境层吃到食物后，蛇长度应增加。"""
        self.env.reset(seed=2)

        head_row, head_col = self.env.game.snake[0]
        self.env.game.direction = "right"
        self.env.game.food = (head_row, head_col + 1)

        old_length = len(self.env.game.snake)
        obs, reward, terminated, truncated, info = self.env.step(0)

        assert terminated is False
        assert truncated is False
        assert reward == 10.0
        assert len(self.env.game.snake) == old_length + 1
        assert info["ate_food"] is True
        assert obs.shape == (7, 8, 8)

    def test_wall_collision_returns_terminated(self):
        """撞墙时应 terminated=True。"""
        self.env.reset(seed=3)

        self.env.game.snake = [(0, 4), (1, 4)]
        self.env.game.direction = "up"
        self.env.game.food = (7, 7)

        obs, reward, terminated, truncated, info = self.env.step(0)

        assert obs.shape == (7, 8, 8)
        assert terminated is True
        assert truncated is False
        assert reward == -12.0

    def test_self_collision_returns_terminated(self):
        """撞到自己时应 terminated=True。"""
        self.env.reset(seed=4)

        self.env.game.snake = [
            (3, 3),
            (3, 2),
            (4, 2),
            (4, 3),
            (4, 4),
            (3, 4),
            (2, 4),
            (2, 3),
        ]
        self.env.game.direction = "up"
        self.env.game.food = (0, 0)

        obs, reward, terminated, truncated, info = self.env.step(1)

        assert obs.shape == (7, 8, 8)
        assert terminated is True
        assert truncated is False
        assert reward == -12.0

    def test_truncated_when_too_many_steps_without_food(self):
        """连续多步未吃到食物时应触发 truncated=True。"""
        env = SnakeEnv(width=8, height=8, max_steps_without_food=2)
        try:
            env.reset(seed=5)

            # 放在安全位置，确保前两步都不会吃到食物也不会死亡
            env.game.snake = [(4, 4), (4, 3)]
            env.game.direction = "right"
            env.game.food = (0, 0)

            obs, reward, terminated, truncated, info = env.step(0)
            assert terminated is False
            assert truncated is False
            assert info["steps_without_food"] == 1

            obs, reward, terminated, truncated, info = env.step(1)  # 转向上，仍不吃食物
            assert terminated is False
            assert truncated is True
            assert info["steps_without_food"] == 2
            assert reward == pytest.approx(-0.97)
        finally:
            env.close()

    def test_reward_increases_when_moving_closer_to_food(self):
        """未吃到食物且更接近食物时，应获得额外 shaping 奖励。"""
        env = SnakeEnv(width=8, height=8, max_steps_without_food=10)
        try:
            env.reset(seed=6)
            env.game.snake = [(4, 4), (4, 3)]
            env.game.direction = "right"
            env.game.food = (4, 7)

            obs, reward, terminated, truncated, info = env.step(0)

            assert terminated is False
            assert truncated is False
            assert info["ate_food"] is False
            assert reward == pytest.approx(0.03)
        finally:
            env.close()
