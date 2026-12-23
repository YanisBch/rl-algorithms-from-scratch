import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

env = gym.make('CartPole-v1')

network = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2))

optimizer = optim.Adam(network.parameters(), lr=3e-4)

nb_episodes = 100

episode = True
while episode:
    observation, info = env.reset()
    log_prob = []
    reward_list = []

    episode_over = False
    while not episode_over:
        observation_tensor = torch.FloatTensor(observation)
        outputs = network(observation_tensor)
        # Distribution from outputs and sample of action
        dist = Categorical(logits=outputs)
        action = dist.sample()
        log_prob.append(dist.log_prob(action))

        observation, reward, terminated, truncated, info = env.step(action.item())
        reward_list.append(reward)
        episode_over = terminated or truncated

    nb_episodes -= 1

    if nb_episodes == 0:
        episode = False

    # Compute discounted reward
    gamma = 0.99
    g = 0
    returns = []
    for i in range(len(reward_list)-1, -1, -1):
        g = reward_list[i] + gamma * g
        returns.append(g)
    returns.reverse()

    # Policy loss
    log_prob_tensor = torch.stack(log_prob)
    returns = torch.FloatTensor(returns)
    score_function = log_prob_tensor * returns
    loss = torch.sum(score_function)

env.close()