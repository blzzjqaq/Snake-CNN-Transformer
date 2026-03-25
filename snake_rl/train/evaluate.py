"""
evaluate.py
-----------
加载训练好的 DQN 或 CNN+Transformer DQN 模型，在贪吃蛇环境中进行评估。

功能：
- 支持 CnnDQN 与 CnnTransformerDQN
- 按训练配置自动构建环境与模型
- 评估模式下运行若干局游戏
- 不使用 epsilon 探索，直接贪心选择动作
- 输出平均 reward、平均长度、最长长度、平均存活步数
- 可选开启 pygame 可视化播放

说明：
- 为了尽量复用之前 CNN 演示版的显示效果，当前评估脚本在 --render 时
  使用自定义 pygame 绘制逻辑，而不是直接调用 SnakeEnv.render()。
- 因此窗口大小、播放速度、HUD 风格会尽量与之前保持一致。

推荐运行方式：
    python -m snake_rl.train.evaluate --checkpoint checkpoints/best.pt
    python -m snake_rl.train.evaluate --checkpoint checkpoints/transformer_dqn/best.pt --render
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pygame
import torch

from snake_rl.agents.dqn_agent import DQNAgent
from snake_rl.env import FrameStackWrapper, SnakeEnv
from snake_rl.models.cnn_dqn import CnnDQN
from snake_rl.models.cnn_transformer_dqn import CnnTransformerDQN
from snake_rl.train.train_dqn import _build_agent_config, _load_config, _select_device


# -----------------------------
# 颜色配置：尽量保持和之前 CNN 演示版一致
# -----------------------------
COLOR_BG = (18, 18, 18)
COLOR_GRID = (90, 90, 90)
COLOR_SNAKE_BODY = (60, 190, 80)
COLOR_SNAKE_HEAD = (245, 220, 70)
COLOR_FOOD = (220, 70, 70)
COLOR_TEXT = (235, 235, 235)
COLOR_PANEL = (28, 28, 28)


def render_game(
    surface: pygame.Surface,
    game_state: Dict,
    cell_size: int = 60,
    info_panel_height: int = 80,
) -> None:
    """复用之前 CNN 演示版的棋盘绘制风格。"""
    width = int(game_state["width"])
    height = int(game_state["height"])
    board_width_px = width * cell_size
    board_height_px = height * cell_size

    surface.fill(COLOR_BG)
    pygame.draw.rect(surface, COLOR_BG, (0, 0, board_width_px, board_height_px))

    for x in range(width + 1):
        px = x * cell_size
        pygame.draw.line(surface, COLOR_GRID, (px, 0), (px, board_height_px), width=1)

    for y in range(height + 1):
        py = y * cell_size
        pygame.draw.line(surface, COLOR_GRID, (0, py), (board_width_px, py), width=1)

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
    """复用之前 CNN 演示版 HUD 风格。"""
    line_1 = f"Episode: {episode}    Reward: {reward:6.2f}    Length: {snake_length}"
    line_2 = f"Score: {score}    Steps: {steps}    ESC / Close Window to Quit"

    text_1 = font.render(line_1, True, COLOR_TEXT)
    text_2 = font.render(line_2, True, COLOR_TEXT)

    surface.blit(text_1, (16, board_pixel_height + 14))
    surface.blit(text_2, (16, board_pixel_height + 42))


def _build_eval_model(config: Dict) -> tuple[type[torch.nn.Module], Dict, bool]:
    """
    根据配置构建评估用模型信息。

    返回:
        model_cls
        model_kwargs
        use_frame_stack
    """
    model_cfg = config.get("model", {})
    dqn_cfg = config.get("dqn", {})
    model_name = model_cfg.get("name", "CnnDQN")

    if model_name == "CnnDQN":
        model_cls = CnnDQN
        model_kwargs = {
            "in_channels": model_cfg.get("in_channels", 7),
            "num_actions": model_cfg.get("num_actions", 3),
            "hidden_dim": model_cfg.get("hidden_dim", 128),
            "dueling": model_cfg.get("dueling", dqn_cfg.get("dueling", False)),
        }
        return model_cls, model_kwargs, False

    if model_name == "CnnTransformerDQN":
        model_cls = CnnTransformerDQN
        model_kwargs = {
            "in_channels": model_cfg.get("in_channels", 7),
            "num_actions": model_cfg.get("num_actions", 3),
            "sequence_length": model_cfg.get("sequence_length", 4),
            "d_model": model_cfg.get("d_model", 128),
            "nhead": model_cfg.get("nhead", 4),
            "num_layers": model_cfg.get("num_layers", 2),
            "dim_feedforward": model_cfg.get("dim_feedforward", 256),
            "dropout": model_cfg.get("dropout", 0.0),
            "pooling": model_cfg.get("pooling", "last"),
        }
        return model_cls, model_kwargs, True

    raise ValueError(f"Unsupported model name: {model_name}")


def _create_env(config: Dict) -> SnakeEnv:
    """根据配置创建评估环境，必要时包裹 FrameStackWrapper。"""
    env_cfg = config.get("env", {})
    model_cfg = config.get("model", {})

    grid_size = int(env_cfg.get("grid_size", 8))
    max_steps_without_food = int(
        env_cfg.get("max_steps_without_food", env_cfg.get("max_steps_per_episode", 200))
    )

    base_env = SnakeEnv(
        width=grid_size,
        height=grid_size,
        render_mode=None,
        max_steps_without_food=max_steps_without_food,
        reward_eat=env_cfg.get("reward_eat", 10.0),
        reward_die=env_cfg.get("reward_die", -12.0),
        reward_step=env_cfg.get("reward_step", -0.02),
        reward_closer=env_cfg.get("reward_closer", 0.05),
        reward_farther=env_cfg.get("reward_farther", -0.05),
        reward_truncated=env_cfg.get("reward_truncated", -1.0),
    )

    if model_cfg.get("name", "CnnDQN") == "CnnTransformerDQN":
        sequence_length = int(model_cfg.get("sequence_length", 4))
        return FrameStackWrapper(base_env, num_frames=sequence_length)

    return base_env


def _create_agent(config: Dict, device: torch.device) -> DQNAgent:
    """根据配置创建评估 agent。"""
    model_cls, model_kwargs, _ = _build_eval_model(config)
    agent = DQNAgent(
        model_cls=model_cls,
        model_kwargs=model_kwargs,
        config=_build_agent_config(config),
        device=str(device),
    )
    return agent


def _init_render_window(config: Dict) -> tuple[pygame.Surface, pygame.time.Clock, pygame.font.Font, int, int]:
    """初始化与之前 CNN 演示版尽量一致的 pygame 窗口。"""
    render_cfg = config.get("render", {})
    env_cfg = config.get("env", {})

    cell_size = int(render_cfg.get("cell_size", 60))
    fps = int(render_cfg.get("fps", 6))
    grid_size = int(env_cfg.get("grid_size", 8))
    info_panel_height = 80

    pygame.init()
    pygame.font.init()

    screen_width = grid_size * cell_size
    screen_height = grid_size * cell_size + info_panel_height
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("Snake RL Evaluation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 22)

    return screen, clock, font, cell_size, fps


def evaluate(
    checkpoint: str,
    config_path: str = "configs/cnn_dqn.yaml",
    num_episodes: int = 20,
    render: bool = False,
) -> Dict[str, float]:
    """
    评估指定 checkpoint 的模型表现。

    输出指标：
    - 平均 reward
    - 平均长度
    - 最长长度
    - 平均存活步数
    """
    config = _load_config(config_path)
    device = _select_device(config)

    print("=" * 60)
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"current device: {device}")
    if torch.cuda.is_available() and device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(device)}")
    print("=" * 60)

    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    env = _create_env(config)
    agent = _create_agent(config, device)
    agent.load(str(checkpoint_path))
    agent.epsilon = 0.0
    agent.online_net.eval()
    agent.target_net.eval()

    screen = None
    clock = None
    font = None
    cell_size = 60
    fps = 6
    if render:
        screen, clock, font, cell_size, fps = _init_render_window(config)

    rewards = []
    lengths = []
    steps_list = []
    scores = []

    try:
        running = True
        for episode in range(1, num_episodes + 1):
            if not running:
                break

            obs, info = env.reset()
            terminated = False
            truncated = False
            episode_reward = 0.0
            episode_steps = 0
            last_reward = 0.0

            while not terminated and not truncated and running:
                if render:
                    assert clock is not None and screen is not None and font is not None
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            running = False
                        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                            running = False

                    if not running:
                        break

                action = agent.select_action(obs, training=False)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += float(reward)
                episode_steps += 1
                last_reward = float(reward)

                if render:
                    game = env.unwrapped.game
                    game_state = game.get_state()
                    render_game(
                        surface=screen,
                        game_state=game_state,
                        cell_size=cell_size,
                        info_panel_height=80,
                    )
                    draw_hud(
                        surface=screen,
                        font=font,
                        episode=episode,
                        reward=last_reward,
                        snake_length=int(info.get("snake_length", len(game.snake))),
                        score=int(info.get("score", game.score)),
                        steps=int(info.get("steps", game.steps)),
                        board_pixel_height=game.height * cell_size,
                    )
                    pygame.display.flip()
                    clock.tick(fps)

            if not running:
                break

            snake_length = int(info.get("snake_length", len(env.unwrapped.game.snake)))
            score = int(info.get("score", 0))

            rewards.append(episode_reward)
            lengths.append(snake_length)
            steps_list.append(episode_steps)
            scores.append(score)

            print(
                f"[Eval Episode {episode:3d}/{num_episodes}] "
                f"reward={episode_reward:8.2f} "
                f"score={score:3d} "
                f"length={snake_length:3d} "
                f"steps={episode_steps:4d}"
            )

    finally:
        env.close()
        if render:
            pygame.quit()

    if not rewards:
        metrics = {
            "avg_reward": 0.0,
            "avg_length": 0.0,
            "max_length": 0.0,
            "avg_steps": 0.0,
            "avg_score": 0.0,
        }
    else:
        metrics = {
            "avg_reward": float(np.mean(rewards)),
            "avg_length": float(np.mean(lengths)),
            "max_length": float(np.max(lengths)),
            "avg_steps": float(np.mean(steps_list)),
            "avg_score": float(np.mean(scores)),
        }

    print("\n" + "=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    print(f"Episodes           : {len(rewards)}")
    print(f"Average reward     : {metrics['avg_reward']:.3f}")
    print(f"Average length     : {metrics['avg_length']:.3f}")
    print(f"Max length         : {metrics['max_length']:.0f}")
    print(f"Average steps      : {metrics['avg_steps']:.3f}")
    print(f"Average score      : {metrics['avg_score']:.3f}")
    print("=" * 60)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Snake DQN model")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型权重路径")
    parser.add_argument("--config", type=str, default="configs/cnn_dqn.yaml", help="训练配置路径")
    parser.add_argument("--episodes", type=int, default=20, help="评估局数")
    parser.add_argument("--render", action="store_true", help="是否开启 pygame 可视化")
    args = parser.parse_args()

    evaluate(
        checkpoint=args.checkpoint,
        config_path=args.config,
        num_episodes=args.episodes,
        render=args.render,
    )


if __name__ == "__main__":
    main()
