"""
train_transformer_dqn.py
------------------------
CNN + Transformer + DQN 训练主循环。

功能：
- 读取 YAML 配置
- 创建 SnakeEnv + FrameStackWrapper + DQNAgent
- 使用最近 T 帧作为状态输入
- 使用 CnnTransformerDQN 进行训练
- 按 episode 与环境交互训练
- 每步执行：选动作 / 交互 / 存经验 / 更新模型
- 定期打印日志与保存模型
- 记录训练指标：episode reward、snake length、steps、score、loss、epsilon

设计原则：
- 尽量与 train_dqn.py 保持一致
- 仅在环境输入和模型构建处做最小差异修改
- 便于和 CNN baseline 做对比实验

运行示例：
    python -m snake_rl.train.train_transformer_dqn
    python -m snake_rl.train.train_transformer_dqn --config configs/dqn.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from snake_rl.agents.dqn_agent import DQNAgent
from snake_rl.env import FrameStackWrapper, SnakeEnv
from snake_rl.models.cnn_transformer_dqn import CnnTransformerDQN
from snake_rl.train.train_dqn import (
    _build_agent_config,
    _init_metrics_csv,
    _load_config,
    _print_device_info,
    _select_device,
)
from snake_rl.train.utils import Logger, set_seed


def _build_transformer_model_kwargs(config: dict) -> tuple[type[CnnTransformerDQN], dict]:
    """根据配置构建 CNNTransformerDQN 参数。"""
    model_cfg = config.get("model", {})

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
    return model_cls, model_kwargs


def train_transformer(config_path: str = "configs/transformer_dqn.yaml") -> None:
    """读取配置并启动 CNN + Transformer + DQN 训练。"""
    config = _load_config(config_path)

    seed = config.get("seed", 42)
    set_seed(seed)

    device = _select_device(config)
    _print_device_info(device)

    env_cfg = config.get("env", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("train", {})
    logging_cfg = config.get("logging", {})
    render_cfg = config.get("render", {})

    grid_size = env_cfg.get("grid_size", 8)
    max_steps_without_food = env_cfg.get(
        "max_steps_without_food",
        env_cfg.get("max_steps_per_episode", 200),
    )
    render_mode = render_cfg.get("mode") if render_cfg.get("enabled", False) else None
    sequence_length = int(model_cfg.get("sequence_length", 4))

    base_env = SnakeEnv(
        width=grid_size,
        height=grid_size,
        render_mode=render_mode,
        max_steps_without_food=max_steps_without_food,
        reward_eat=env_cfg.get("reward_eat", 10.0),
        reward_die=env_cfg.get("reward_die", -12.0),
        reward_step=env_cfg.get("reward_step", -0.02),
        reward_closer=env_cfg.get("reward_closer", 0.05),
        reward_farther=env_cfg.get("reward_farther", -0.05),
        reward_truncated=env_cfg.get("reward_truncated", -1.0),
    )
    env = FrameStackWrapper(base_env, num_frames=sequence_length)

    model_cls, model_kwargs = _build_transformer_model_kwargs(config)
    agent = DQNAgent(
        model_cls=model_cls,
        model_kwargs=model_kwargs,
        config=_build_agent_config(config),
        device=str(device),
    )

    log_dir = Path(logging_cfg.get("log_dir", "runs")) / "transformer_dqn"
    save_dir = Path(logging_cfg.get("save_dir", "checkpoints")) / "transformer_dqn"
    log_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    logger = Logger(log_dir=str(log_dir))
    metrics_file, metrics_writer = _init_metrics_csv(log_dir)

    num_episodes = int(train_cfg.get("num_episodes", 5000))
    warmup_steps = int(train_cfg.get("warmup_steps", 1000))
    learn_every_steps = int(train_cfg.get("learn_every_steps", 1))
    save_every_episodes = int(logging_cfg.get("save_every_episodes", 500))
    log_every_episodes = int(logging_cfg.get("log_every_episodes", 10))

    global_step = 0
    best_score = -np.inf

    try:
        for episode in range(1, num_episodes + 1):
            obs, info = env.reset(seed=seed + episode)
            episode_reward = 0.0
            episode_losses: list[float] = []
            terminated = False
            truncated = False
            episode_steps = 0

            while not terminated and not truncated:
                # obs.shape = [T, C, H, W]
                action = agent.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                # state / next_state 都是序列状态 [T, C, H, W]
                agent.store_transition(obs, action, reward, next_obs, done)

                global_step += 1
                episode_steps += 1
                episode_reward += reward
                obs = next_obs

                if global_step >= warmup_steps and global_step % learn_every_steps == 0:
                    loss = agent.update()
                    if loss is not None:
                        episode_losses.append(loss)

                if render_mode is not None:
                    env.render()

            snake_length = int(info.get("snake_length", len(env.unwrapped.game.snake)))
            score = int(info.get("score", 0))
            avg_loss = float(np.mean(episode_losses)) if episode_losses else float("nan")

            # 基础 logger（reward / score / epsilon）
            logger.log(episode, episode_reward, score, agent.epsilon)

            # 额外记录指标
            metrics_writer.writerow([
                episode,
                f"{episode_reward:.4f}",
                snake_length,
                episode_steps,
                score,
                f"{agent.epsilon:.6f}",
                f"{avg_loss:.6f}" if not np.isnan(avg_loss) else "nan",
                len(agent),
            ])
            metrics_file.flush()

            if logger.writer is not None:
                logger.writer.add_scalar("snake/length", snake_length, episode)
                logger.writer.add_scalar("episode/steps", episode_steps, episode)
                logger.writer.add_scalar("buffer/size", len(agent), episode)
                logger.writer.add_scalar("model/sequence_length", sequence_length, episode)
                if not np.isnan(avg_loss):
                    logger.writer.add_scalar("loss/episode_avg", avg_loss, episode)

            if episode % log_every_episodes == 0 or episode == 1:
                print(
                    f"[Transformer Episode {episode:5d}/{num_episodes}] "
                    f"reward={episode_reward:8.2f} "
                    f"score={score:3d} "
                    f"length={snake_length:3d} "
                    f"steps={episode_steps:4d} "
                    f"epsilon={agent.epsilon:6.4f} "
                    f"loss={avg_loss if not np.isnan(avg_loss) else float('nan'):.4f} "
                    f"buffer={len(agent):5d}"
                )

            if episode % save_every_episodes == 0:
                ckpt_path = save_dir / f"transformer_dqn_ep{episode}.pt"
                agent.save(str(ckpt_path))
                print(f"Saved checkpoint: {ckpt_path}")

            if score > best_score:
                best_score = score
                best_path = save_dir / "best.pt"
                agent.save(str(best_path))

        final_path = save_dir / "last.pt"
        agent.save(str(final_path))
        print(f"Training complete. Best score={best_score}, final checkpoint={final_path}")

    finally:
        env.close()
        logger.close()
        metrics_file.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN+Transformer DQN on Snake")
    parser.add_argument("--config", type=str, default="configs/transformer_dqn.yaml", help="配置文件路径")
    args = parser.parse_args()
    train_transformer(config_path=args.config)


if __name__ == "__main__":
    main()
