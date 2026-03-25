"""
manual_env_test.py
------------------
基于 Pygame 的手动环境测试脚本。

功能：
- 创建 SnakeEnv
- reset 后循环随机采样动作
- 使用固定窗口持续渲染 8x8 棋盘动画
- 每局结束后自动 reset
- 屏幕显示基础信息：episode / reward / snake length / score / steps
- 支持关闭窗口时安全退出

推荐运行方式：
    C:\ProgramData\anaconda3\python.exe -m snake_rl.scripts.manual_env_test

若想直接运行脚本文件，也可尝试：
    C:\ProgramData\anaconda3\python.exe snake_rl\scripts\manual_env_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

# ---------------------------------------------------------------------
# 兼容两种运行方式：
# 1. python -m snake_rl.scripts.manual_env_test
# 2. python snake_rl/scripts/manual_env_test.py
# ---------------------------------------------------------------------
if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import pygame

from snake_rl.env.snake_env import SnakeEnv


# -----------------------------
# 颜色配置
# -----------------------------
COLOR_BG = (18, 18, 18)          # 深灰背景
COLOR_GRID = (90, 90, 90)        # 浅灰网格
COLOR_SNAKE_BODY = (60, 190, 80) # 绿色蛇身
COLOR_SNAKE_HEAD = (245, 220, 70) # 黄色蛇头
COLOR_FOOD = (220, 70, 70)       # 红色食物
COLOR_TEXT = (235, 235, 235)     # 文字颜色
COLOR_PANEL = (28, 28, 28)       # 底部信息栏


def render_game(
    surface: pygame.Surface,
    game_state: Dict,
    cell_size: int = 60,
    info_panel_height: int = 80,
) -> None:
    """
    在给定 surface 上绘制当前贪吃蛇棋盘。

    参数:
        surface           : pygame Surface
        game_state        : 包含 snake / food / width / height 等字段的状态字典
        cell_size         : 每个格子的像素大小
        info_panel_height : 底部信息栏高度
    """
    width = int(game_state["width"])
    height = int(game_state["height"])
    board_width_px = width * cell_size
    board_height_px = height * cell_size

    # 背景
    surface.fill(COLOR_BG)

    # 棋盘背景区域
    pygame.draw.rect(surface, COLOR_BG, (0, 0, board_width_px, board_height_px))

    # 网格线
    for x in range(width + 1):
        px = x * cell_size
        pygame.draw.line(surface, COLOR_GRID, (px, 0), (px, board_height_px), width=1)

    for y in range(height + 1):
        py = y * cell_size
        pygame.draw.line(surface, COLOR_GRID, (0, py), (board_width_px, py), width=1)

    # 食物
    food = game_state.get("food")
    if food is not None:
        row, col = food
        margin = max(5, cell_size // 8)
        food_rect = pygame.Rect(
            col * cell_size + margin,
            row * cell_size + margin,
            cell_size - 2 * margin,
            cell_size - 2 * margin,
        )
        pygame.draw.rect(surface, COLOR_FOOD, food_rect, border_radius=10)

    # 蛇身与蛇头
    snake = game_state.get("snake", [])
    for idx, (row, col) in enumerate(snake):
        margin = max(3, cell_size // 10)
        snake_rect = pygame.Rect(
            col * cell_size + margin,
            row * cell_size + margin,
            cell_size - 2 * margin,
            cell_size - 2 * margin,
        )
        color = COLOR_SNAKE_HEAD if idx == 0 else COLOR_SNAKE_BODY
        pygame.draw.rect(surface, color, snake_rect, border_radius=10)

    # 底部信息栏背景
    pygame.draw.rect(
        surface,
        COLOR_PANEL,
        (0, board_height_px, board_width_px, info_panel_height),
    )


def draw_hud(
    surface: pygame.Surface,
    font: pygame.font.Font,
    episode: int,
    reward: float,
    snake_length: int,
    score: int,
    steps: int,
    board_pixel_height: int,
) -> None:
    """绘制底部 HUD 信息。"""
    line_1 = f"Episode: {episode}    Reward: {reward:6.2f}    Length: {snake_length}"
    line_2 = f"Score: {score}    Steps: {steps}    ESC / Close Window to Quit"

    text_1 = font.render(line_1, True, COLOR_TEXT)
    text_2 = font.render(line_2, True, COLOR_TEXT)

    surface.blit(text_1, (16, board_pixel_height + 14))
    surface.blit(text_2, (16, board_pixel_height + 42))


def run_manual_env_test(
    cell_size: int = 60,
    fps: int = 6,
    width: int = 8,
    height: int = 8,
    max_steps_without_food: int = 50,
) -> None:
    """
    启动随机策略的 Pygame 手动环境测试。

    参数:
        cell_size              : 单格像素大小，例如 60 表示 60x60
        fps                    : 刷新速度，建议 5~8，便于观察
        width, height          : 棋盘尺寸（当前项目默认 8x8）
        max_steps_without_food : 超过多少步未吃到食物则自动截断并 reset
    """
    pygame.init()
    pygame.font.init()

    info_panel_height = 80
    screen_width = width * cell_size
    screen_height = height * cell_size + info_panel_height

    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("Snake RL Manual Environment Test")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 22)

    env = SnakeEnv(
        width=width,
        height=height,
        render_mode=None,
        max_steps_without_food=max_steps_without_food,
    )

    episode = 1
    obs, info = env.reset()
    last_reward = 0.0
    running = True

    try:
        while running:
            # 处理窗口事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False

            if not running:
                break

            # 随机策略与环境交互
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            last_reward = reward

            # 绘制当前帧
            game_state = env.game.get_state()
            render_game(
                surface=screen,
                game_state=game_state,
                cell_size=cell_size,
                info_panel_height=info_panel_height,
            )
            draw_hud(
                surface=screen,
                font=font,
                episode=episode,
                reward=last_reward,
                snake_length=int(info.get("snake_length", len(env.game.snake))),
                score=int(info.get("score", env.game.score)),
                steps=int(info.get("steps", env.game.steps)),
                board_pixel_height=height * cell_size,
            )
            pygame.display.flip()
            clock.tick(fps)

            # 当前局结束后自动 reset
            if terminated or truncated:
                episode += 1
                obs, info = env.reset()
                last_reward = 0.0

    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    run_manual_env_test()
