import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from DQN.dqn import nb_episodes

env = gym.make('CartPole-v1')

network = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2))

optimizer = optim.Adam(network.parameters(), lr=3e-4)



env.close()