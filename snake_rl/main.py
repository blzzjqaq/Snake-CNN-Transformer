"""
main.py
-------
项目统一入口。
支持通过命令行参数选择运行模式：train（CNN 训练）、
train-transformer（Transformer 训练）或 eval（评估）。

用法示例:
    python main.py train --config snake_rl/configs/cnn_dqn.yaml
    python main.py train-transformer --config snake_rl/configs/transformer_dqn.yaml
    python main.py eval --checkpoint checkpoints/best.pt --config snake_rl/configs/cnn_dqn.yaml --render
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="Snake RL — 贪吃蛇强化学习")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    train_parser = subparsers.add_parser("train", help="启动 CNN + DQN 训练")
    train_parser.add_argument(
        "--config", type=str, default="snake_rl/configs/cnn_dqn.yaml",
        help="训练配置文件路径"
    )

    train_transformer_parser = subparsers.add_parser("train-transformer", help="启动 CNN+Transformer+DQN 训练")
    train_transformer_parser.add_argument(
        "--config", type=str, default="snake_rl/configs/transformer_dqn.yaml",
        help="训练配置文件路径"
    )

    eval_parser = subparsers.add_parser("eval", help="评估已训练模型")
    eval_parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="模型权重文件路径（.pt）"
    )
    eval_parser.add_argument("--config", type=str, default="snake_rl/configs/cnn_dqn.yaml", help="评估配置文件路径")
    eval_parser.add_argument("--episodes", type=int, default=20, help="评估局数")
    eval_parser.add_argument("--render", action="store_true", help="开启 Pygame 可视化")

    args = parser.parse_args()

    if args.mode == "train":
        from snake_rl.train.train_dqn import train
        train(config_path=args.config)

    elif args.mode == "train-transformer":
        from snake_rl.train.train_transformer_dqn import train_transformer
        train_transformer(config_path=args.config)

    elif args.mode == "eval":
        from snake_rl.train.evaluate import evaluate
        evaluate(
            checkpoint=args.checkpoint,
            config_path=args.config,
            num_episodes=args.episodes,
            render=args.render,
        )


if __name__ == "__main__":
    main()

