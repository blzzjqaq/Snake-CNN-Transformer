"""
utils.py
--------
训练辅助工具集。
包含：随机种子固定、TensorBoard / CSV 日志记录器、学习率调度等通用功能。
"""

import random
import csv
import time
import numpy as np
from pathlib import Path
from typing import Optional


def set_seed(seed: int = 42):
    """固定所有随机种子以保证可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class Logger:
    """
    轻量级训练日志记录器。
    同时写入 CSV 文件，并尝试写入 TensorBoard（可选）。
    参数:
        log_dir: 日志输出目录
    """

    def __init__(self, log_dir: str = "runs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.start_time = time.time()

        # CSV 日志
        self.csv_path = self.log_dir / "train_log.csv"
        self._csv_file = open(self.csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["episode", "total_reward", "score", "epsilon", "elapsed_s"])

        # TensorBoard（可选）
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
        except ImportError:
            pass

    def log(self, episode: int, total_reward: float, score: int, epsilon: float):
        """记录一个 episode 的统计数据。"""
        elapsed = time.time() - self.start_time
        self._csv_writer.writerow([episode, total_reward, score, epsilon, f"{elapsed:.1f}"])
        self._csv_file.flush()

        if self.writer is not None:
            self.writer.add_scalar("reward/episode", total_reward, episode)
            self.writer.add_scalar("score/episode",  score,        episode)
            self.writer.add_scalar("epsilon",         epsilon,      episode)

    def close(self):
        """关闭所有日志资源。"""
        self._csv_file.close()
        if self.writer is not None:
            self.writer.close()


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """计算滑动平均，边界使用逐步扩展窗口。"""
    if window <= 1 or len(values) == 0:
        return values.astype(np.float64, copy=True)

    smoothed = np.empty(len(values), dtype=np.float64)
    cumsum = np.cumsum(values, dtype=np.float64)

    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        total = cumsum[idx] - (cumsum[start - 1] if start > 0 else 0.0)
        smoothed[idx] = total / (idx - start + 1)

    return smoothed


def plot_training_metrics(
    metrics_csv: str,
    output_png: Optional[str] = None,
    smooth_window: int = 20,
) -> Path:
    """
    从 episode_metrics.csv 读取训练指标并绘制可视化曲线。

    至少包含：
    - episode reward 曲线
    - 平均长度曲线
    - steps 曲线（额外）

    参数:
        metrics_csv   : 训练脚本输出的 episode_metrics.csv 路径
        output_png    : 保存图片路径；若为 None，则默认保存到 metrics_csv 同目录
        smooth_window : 滑动平均窗口大小

    返回:
        保存后的 PNG 路径
    """
    csv_path = Path(metrics_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {metrics_csv}")

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for plotting training metrics") from exc

    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError(f"Metrics CSV is empty: {metrics_csv}")

    episodes = np.asarray([int(row["episode"]) for row in rows], dtype=np.int32)
    rewards = np.asarray([float(row["episode_reward"]) for row in rows], dtype=np.float32)
    lengths = np.asarray([float(row["snake_length"]) for row in rows], dtype=np.float32)
    steps = np.asarray([float(row["steps"]) for row in rows], dtype=np.float32)

    reward_avg = _moving_average(rewards, smooth_window)
    length_avg = _moving_average(lengths, smooth_window)
    steps_avg = _moving_average(steps, smooth_window)

    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    fig.suptitle("Snake RL Training Metrics", fontsize=16)

    axes[0].plot(episodes, rewards, color="#5B8FF9", alpha=0.30, linewidth=1.0, label="reward")
    axes[0].plot(episodes, reward_avg, color="#1D39C4", linewidth=2.0, label=f"reward_ma{smooth_window}")
    axes[0].set_ylabel("Episode Reward")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(episodes, lengths, color="#61DDAA", alpha=0.30, linewidth=1.0, label="length")
    axes[1].plot(episodes, length_avg, color="#237804", linewidth=2.0, label=f"length_ma{smooth_window}")
    axes[1].set_ylabel("Snake Length")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    axes[2].plot(episodes, steps, color="#F6BD16", alpha=0.30, linewidth=1.0, label="steps")
    axes[2].plot(episodes, steps_avg, color="#AD6800", linewidth=2.0, label=f"steps_ma{smooth_window}")
    axes[2].set_ylabel("Episode Steps")
    axes[2].set_xlabel("Episode")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend()

    plt.tight_layout(rect=(0, 0, 1, 0.97))

    if output_png is None:
        output_path = csv_path.parent / "training_metrics.png"
    else:
        output_path = Path(output_png)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path

