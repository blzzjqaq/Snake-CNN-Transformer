"""
train_dqn.py
------------
DQN 训练主循环。

功能：
- 读取 YAML 配置
- 创建 SnakeEnv、DQNAgent、ReplayBuffer（由 agent 内部管理）
- 按 episode 与环境交互训练
- 每步执行：选动作 / 交互 / 存经验 / 更新模型
- 定期打印日志与保存模型
- 记录训练指标：episode reward、snake length、steps、score、loss、epsilon

运行示例：
    python -m snake_rl.train.train_dqn
    python main.py train --config configs/dqn.yaml
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import yaml

from snake_rl.agents.dqn_agent import DQNAgent
from snake_rl.env.snake_env import SnakeEnv
from snake_rl.models.cnn_dqn import CnnDQN
from snake_rl.models.cnn_transformer_dqn import CnnTransformerDQN
from snake_rl.train.utils import Logger, set_seed


def _resolve_config_path(config_path: str) -> Path:
    """解析配置文件路径，兼容从项目根目录或包目录启动。"""
    path = Path(config_path)
    if path.exists():
        return path

    package_root = Path(__file__).resolve().parents[1]
    alt_path = package_root / config_path
    if alt_path.exists():
        return alt_path

    raise FileNotFoundError(f"Config file not found: {config_path}")


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并字典，override 优先。"""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config(config_path: str) -> Dict[str, Any]:
    """加载主配置，并按需合并 default.yaml。"""
    config_file = _resolve_config_path(config_path)
    config = _load_yaml(config_file)

    defaults = config.get("defaults", [])
    if defaults:
        merged: Dict[str, Any] = {}
        for item in defaults:
            if item == "default":
                default_path = config_file.parent / "default.yaml"
                default_cfg = _load_yaml(default_path)
                merged = _merge_dict(merged, default_cfg)
        config = _merge_dict(merged, config)

    return config


def _build_model(model_cfg: Dict[str, Any], dqn_cfg: Dict[str, Any]):
    """根据配置构建模型类与参数。"""
    model_name = model_cfg.get("name", "CnnDQN")

    if model_name == "CnnDQN":
        model_cls = CnnDQN
        model_kwargs = {
            "in_channels": model_cfg.get("in_channels", 7),
            "num_actions": model_cfg.get("num_actions", 3),
            "hidden_dim": model_cfg.get("hidden_dim", 128),
            "dueling": model_cfg.get("dueling", dqn_cfg.get("dueling", False)),
        }
        return model_cls, model_kwargs

    if model_name == "CnnTransformerDQN":
        model_cls = CnnTransformerDQN
        model_kwargs = {
            "in_channels": model_cfg.get("in_channels", 7),
            "num_actions": model_cfg.get("num_actions", 3),
            "d_model": model_cfg.get("d_model", 64),
            "nhead": model_cfg.get("nhead", 4),
            "num_layers": model_cfg.get("num_layers", 2),
        }
        return model_cls, model_kwargs

    raise ValueError(f"Unsupported model name: {model_name}")


def _build_agent_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """将分块 YAML 配置整理为 DQNAgent 所需的扁平超参数字典。"""
    train_cfg = config.get("train", {})
    dqn_cfg = config.get("dqn", {})
    optimizer_cfg = config.get("optimizer", {})
    exploration_cfg = config.get("exploration", {})

    return {
        "gamma": dqn_cfg.get("gamma", 0.99),
        "batch_size": dqn_cfg.get("batch_size", 64),
        "buffer_size": dqn_cfg.get("buffer_size", 20000),
        "target_update_freq": dqn_cfg.get("target_update_freq", 200),
        "lr": optimizer_cfg.get("lr", 1e-3),
        "grad_clip": train_cfg.get("grad_clip", 10.0),
        "epsilon_start": exploration_cfg.get("epsilon_start", 1.0),
        "epsilon_end": exploration_cfg.get("epsilon_end", 0.05),
        "epsilon_decay": exploration_cfg.get("epsilon_decay", 0.9995),
    }


def _init_metrics_csv(log_dir: Path) -> Tuple[Any, csv.writer]:
    """初始化训练指标 CSV 文件。"""
    csv_path = log_dir / "episode_metrics.csv"
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow([
        "episode",
        "episode_reward",
        "snake_length",
        "steps",
        "score",
        "epsilon",
        "avg_loss",
        "buffer_size",
    ])
    return csv_file, writer


def _select_device(config: Dict[str, Any]) -> torch.device:
    """根据配置和 CUDA 可用性选择训练设备。"""
    device_cfg = config.get("device", "auto")

    if device_cfg == "cuda":
        if not torch.cuda.is_available():
            print("[Warning] device='cuda' but CUDA is not available. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")

    if device_cfg == "cpu":
        return torch.device("cpu")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _print_device_info(device: torch.device) -> None:
    """打印当前训练设备信息。"""
    cuda_available = torch.cuda.is_available()
    print("=" * 60)
    print(f"torch.cuda.is_available(): {cuda_available}")
    print(f"current device: {device}")
    if cuda_available and device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(device)}")
    print("=" * 60)


def train(config_path: str = "configs/cnn_dqn.yaml"):
    """读取配置并启动 DQN 训练。"""
    config = _load_config(config_path)

    seed = config.get("seed", 42)
    set_seed(seed)

    device = _select_device(config)
    _print_device_info(device)

    env_cfg = config.get("env", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("train", {})
    dqn_cfg = config.get("dqn", {})
    logging_cfg = config.get("logging", {})
    render_cfg = config.get("render", {})

    grid_size = env_cfg.get("grid_size", 8)
    max_steps_without_food = env_cfg.get(
        "max_steps_without_food",
        env_cfg.get("max_steps_per_episode", 200),
    )
    render_mode = render_cfg.get("mode") if render_cfg.get("enabled", False) else None

    env = SnakeEnv(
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

    model_cls, model_kwargs = _build_model(model_cfg, dqn_cfg)
    agent = DQNAgent(
        model_cls=model_cls,
        model_kwargs=model_kwargs,
        config=_build_agent_config(config),
        device=str(device),
    )

    log_dir = Path(logging_cfg.get("log_dir", "runs")) / "cnn_dqn"
    save_dir = Path(logging_cfg.get("save_dir", "checkpoints")) / "cnn_dqn"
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
            episode_losses = []
            terminated = False
            truncated = False
            episode_steps = 0

            while not terminated and not truncated:
                action = agent.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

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

            snake_length = int(info.get("snake_length", len(env.game.snake)))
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
                if not np.isnan(avg_loss):
                    logger.writer.add_scalar("loss/episode_avg", avg_loss, episode)

            if episode % log_every_episodes == 0 or episode == 1:
                print(
                    f"[Episode {episode:5d}/{num_episodes}] "
                    f"reward={episode_reward:8.2f} "
                    f"score={score:3d} "
                    f"length={snake_length:3d} "
                    f"steps={episode_steps:4d} "
                    f"epsilon={agent.epsilon:6.4f} "
                    f"loss={avg_loss if not np.isnan(avg_loss) else float('nan'):.4f} "
                    f"buffer={len(agent):5d}"
                )

            if episode % save_every_episodes == 0:
                ckpt_path = save_dir / f"cnn_dqn_ep{episode}.pt"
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


if __name__ == "__main__":
    train()
