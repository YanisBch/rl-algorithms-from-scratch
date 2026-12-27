# rl-algorithms-from-scratch

Educational implementations of reinforcement learning algorithms, written without an RL library. The repository starts with two of them: tabular Q-learning with NumPy, then DQN with PyTorch. The goal is to understand each algorithm by coding it yourself, then to measure it on Gymnasium environments with a common protocol.

## Table of contents

- [Installation](#installation)
- [Algorithms](#algorithms)
  - [Tabular Q-learning](#tabular-q-learning)
  - [DQN](#dqn)
- [Repository structure](#repository-structure)
- [References](#references)

<a id="installation"></a>
## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Versions are pinned in `requirements.txt` (gymnasium 1.4.0, numpy 2.5.5). The plots also need Matplotlib, and DQN needs PyTorch and the Box2D environments:

```bash
pip install matplotlib torch "gymnasium[box2d]==1.4.0"
```

<a id="algorithms"></a>
## Algorithms

Each algorithm has its own folder.

<a id="tabular-q-learning"></a>
### Tabular Q-learning

Off-policy temporal-difference learning with a Q-table and discretized continuous observations.
Environment: CartPole-v1.
Status: in progress. See [`tabular_qlearning/README.md`](tabular_qlearning/README.md).

<a id="dqn"></a>
### DQN

Q-learning with a neural network instead of a table, a replay buffer and a target network.
Environment: LunarLander-v3.
Status: in progress. The training loop is written in [`DQN/dqn.py`](DQN/dqn.py); results are not published yet.

<a id="repository-structure"></a>
## Repository structure

```
.
├── DQN/
│   └── dqn.py           # networks, replay buffer and training loop
├── common/
│   ├── evaluation.py    # greedy evaluation and policy visualization
│   ├── plotting.py      # moving average and reward curve
│   ├── policies.py      # ε-greedy policy
│   └── seeding.py       # seeds for random, NumPy and the environment
├── tabular_qlearning/
│   ├── README.md        # Q-learning results, limits and usage
│   ├── discretization.py # bounds, discretization and Q-table initialization
│   ├── qlearning.py     # table update and training loop
│   ├── run.py           # entry point: training and evaluation calls
│   └── train/           # saved Q-tables (.npy)
├── requirements.txt
└── README.md
```

<a id="references"></a>
## References

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd edition, 2018)
- [Gymnasium documentation](https://gymnasium.farama.org)
- [OpenAI Spinning Up](https://spinningup.openai.com)
- [CleanRL](https://github.com/vwxyzjn/cleanrl)

## License

This project is released under the [MIT License](LICENSE).
