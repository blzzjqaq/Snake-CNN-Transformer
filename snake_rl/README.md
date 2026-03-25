# Snake RL — 8×8 贪吃蛇强化学习

## 项目目标

在 **8×8** 网格环境中，使用深度强化学习（DRL）训练一个能自主玩贪吃蛇的 Agent。
项目提供两种 Q 网络架构供对比实验：

| 模型 | 描述 |
|------|------|
| `CnnDQN` | 轻量 CNN + 全连接，适合快速验证 |
| `CnnTransformerDQN` | CNN 特征提取 + Transformer Encoder，捕获全局空间关系 |

---

## 目录结构

```
snake_rl/
├── env/             # Gymnasium 环境、游戏逻辑、Pygame 渲染
├── models/          # Q 网络定义（CNN / CNN+Transformer）
├── agents/          # DQN Agent、经验回放缓冲区
├── train/           # 训练主循环、评估脚本、工具函数
├── tests/           # 单元测试
├── configs/         # YAML 超参数配置文件
├── main.py          # 统一命令行入口
└── requirements.txt
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练

```bash
# 使用默认 DQN 配置训练
python main.py train --config configs/dqn.yaml
```

### 3. 评估 & 可视化

```bash
# 评估最佳模型，开启 Pygame 渲染
python main.py eval --checkpoint checkpoints/best.pt --render
```

### 4. 运行测试

```bash
pytest tests/ -v
```

---

## 环境说明

- **观测空间**：`(3, 8, 8)` float32 张量，三个通道分别表示蛇头、蛇身、食物
- **动作空间**：`Discrete(4)`，对应上 / 下 / 左 / 右
- **奖励设计**：吃到食物 `+1.0`，碰撞死亡 `-1.0`，其余步骤 `0.0`

---

## 训练曲线

训练日志会同步写入 `runs/train_log.csv` 与 TensorBoard。

```bash
tensorboard --logdir runs
```

---

## TODO

- [ ] 实现 Prioritized Experience Replay
- [ ] 实现 NoisyNet 探索策略
- [ ] 添加 Dueling DQN 网络头
- [ ] 超参数自动搜索（Optuna）
