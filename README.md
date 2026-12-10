# rl-algorithms-from-scratch

Educational implementations of reinforcement learning algorithms, written without an RL library, with NumPy and then PyTorch. The goal is to understand each algorithm by coding it yourself, then to measure it on Gymnasium environments with a common protocol.

## Table of contents

- [Installation](#installation)
- [Evaluation methodology](#evaluation-methodology)
- [Algorithms](#algorithms)
  - [Dynamic programming](#dynamic-programming)
  - [Monte Carlo](#monte-carlo)
  - [Tabular Q-learning](#tabular-q-learning)
  - [SARSA](#sarsa)
  - [DQN](#dqn)
  - [REINFORCE, A2C and PPO](#reinforce-a2c-and-ppo)
  - [TD3 and SAC](#td3-and-sac)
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

Versions are pinned in `requirements.txt` (gymnasium 1.4.0, numpy 2.5.5).

<a id="evaluation-methodology"></a>
## Evaluation methodology

Every algorithm is measured the same way, so that results are comparable:

- **Greedy evaluation**: after training, the policy is played with ε = 0, without learning, over 100 episodes. The mean of these episodes is the main measure.
- **Several seeds**: each configuration is trained with several independent random seeds. The result is reported as mean ± standard deviation across these training runs.
- **Success threshold**: on CartPole-v1, a mean greater than or equal to 475 over 100 evaluation episodes.
- **Curves**: the raw reward per episode is plotted in the background, and the 100-episode moving average as the main curve, because the raw value is very noisy.

<a id="algorithms"></a>
## Algorithms

Each algorithm has its own folder and README, which contains its usage, results and limits.

<a id="dynamic-programming"></a>
### Dynamic programming

Policy evaluation, policy iteration and value iteration, with a known model of the environment.
Planned environments: GridWorld, FrozenLake.
Status: to do.

<a id="monte-carlo"></a>
### Monte Carlo

Monte Carlo prediction and control with ε-greedy, from complete episodes.
Planned environment: Blackjack.
Status: to do.

<a id="tabular-q-learning"></a>
### Tabular Q-learning

Off-policy temporal-difference learning with a Q-table and discretized continuous observations.
Environment: CartPole-v1.
Status: in progress. See [`tabular_qlearning/README.md`](tabular_qlearning/README.md).

<a id="sarsa"></a>
### SARSA

On-policy variant of Q-learning: the update uses the action actually chosen at the next step.
Planned environments: CliffWalking, Taxi.
Status: to do.

<a id="dqn"></a>
### DQN

Q-learning with a neural network instead of a table, a replay buffer and a target network.
Planned environments: CartPole-v1, LunarLander.
Status: to do.

<a id="reinforce-a2c-and-ppo"></a>
### REINFORCE, A2C and PPO

Policy gradient methods, then actor-critic, then PPO with a clipped ratio.
Planned environments: CartPole-v1, LunarLander.
Status: to do.

<a id="td3-and-sac"></a>
### TD3 and SAC

Continuous control with a double critic for TD3, and entropy regularization for SAC.
Planned environment: Pendulum.
Status: to do.

<a id="repository-structure"></a>
## Repository structure

```
.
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

To be completed.
