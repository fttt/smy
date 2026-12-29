CartPole DQN Practice
基于 Gymnasium CartPole-v1 的 DQN 强化学习复现练习，用于理解强化学习基础流程与深度 Q 网络训练机制。

项目背景
自主练习项目。目标是完整跑通“环境交互 → 经验回放 → 神经网络训练 → 策略评估 → 回放录像”的强化学习基础链路，不涉及自研新算法。

环境与 MDP 四要素
环境：Gymnasium CartPole-v1

状态（State）：4 维连续向量（小车位置、小车速度、杆角度、杆角速度）

动作（Action）：2 个离散动作（向左推、向右推）

奖励（Reward）：每保持平衡一步 +1，杆倒或小车出界结束

目标：最大化累计奖励，使回合长度达到环境上限 500 步

算法与实现要点
算法：DQN（Deep Q-Network）

关键机制：

经验回放（Replay Memory）：存储并随机采样 transition，打破样本相关性

目标网络（Target Network）：稳定 Bellman 更新目标

ε-greedy：平衡探索与利用，随训练衰减

损失函数：Smooth L1 / Huber Loss

网络结构：MLP，输入 4 维状态，输出 2 个动作的 Q 值

训练结果
训练约 120 回合，Moving Average (100) 在第 100 回合后超过 Solved Threshold（200）

单回合最高分达到 500（环境上限），但训练曲线仍有波动，属于 DQN 初期收敛特征

回放验证 3 局：1 局早期出界，后 2 局稳定达到 500 步

训练曲线：

https://results/reward_curve.png

策略回放：

https://results/cartpole_demo.gif

目录结构
text
├── train.py
├── src
│   ├──dqn_agent.py
├── record_video.py
├── requirements.txt
├── results/
│   ├── reward_curve.png
│   ├── cartpole_demo.gif
│   └── ...
└── notes/
    └── learning_notes.md
运行方式
bash
pip install torch gymnasium numpy matplotlib
python train.py
python record_video.py

复现 DQN 基线，完成环境配置、训练、评估、曲线记录和策略回放录像。

补充说明
CartPole 每局 reset 的初始状态是随机采样的，因此同一模型在不同局表现会有差异；评估应多跑几局看平均/稳定性，不能只看单局结果。