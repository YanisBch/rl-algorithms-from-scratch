import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from common.plotting import moving_average, graph_reward_per_episode

env = gym.make('CartPole-v1')

gamma = 0.99
episode_reward = []

network = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2))

optimizer = optim.Adam(network.parameters(), lr=1e-3)

nb_episodes = 1000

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

    # Compute discounted reward
    g = 0
    returns = []
    for i in range(len(reward_list)-1, -1, -1):
        g = reward_list[i] + gamma * g
        returns.append(g)
    returns.reverse()

    # Policy loss
    log_prob_tensor = torch.stack(log_prob)
    returns = torch.FloatTensor(returns)
    weighted_log_probs = log_prob_tensor * returns
    loss = - torch.sum(weighted_log_probs)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    episode_reward.append(sum(reward_list))

    nb_episodes -= 1
    print(nb_episodes)

    if nb_episodes == 0:
        episode = False

env.close()

moving_average = moving_average(10 ,episode_reward)
graph_reward_per_episode(episode_reward, moving_average, 10, "epi1000_lr_1e-4")