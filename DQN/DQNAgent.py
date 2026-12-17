import random

import numpy as np
import torch
from torch import optim
import torch.nn.functional as F
from torch.distributed.checkpoint import load_state_dict

from DQN.network import QNetwork
from DQN.replay_buffer import ReplayBuffer

class DQNAgent:

    def __init__(self, state_dim, action_dim, lr, gamma, epsilon_start, epsilon_end, epsilon_decay, hidden_size, buffer_size, batch_size, warmup, update_frequency):
        self.action_dim = action_dim
        self.warmup = warmup
        self.update_frequency = update_frequency

        self.policy_net = QNetwork(hidden_size ,state_dim, action_dim)
        self.target_net = QNetwork(hidden_size ,state_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_decay = epsilon_decay
        self.epsilon_end = epsilon_end

        self.replay_buffer = ReplayBuffer(buffer_size)
        self.batch_size = batch_size

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

    def select_action(self, state, greedy=False):
        rand = random.random()
        if self.epsilon > rand and not greedy:
            return random.randrange(self.action_dim)
        else:
            tensor_state = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                values = self.policy_net(tensor_state)
                return torch.argmax(values, dim=1).item()

    def store(self, state, action, reward, next_state, terminated):
        self.replay_buffer.add((state, action, reward, next_state, terminated))

    def learn(self):

        if self.warmup <= len(self.replay_buffer):
            batch = self.replay_buffer.sample(self.batch_size)

            batch_obs, batch_action, batch_reward, batch_obs_prime, batch_terminated = zip(
                *batch)

            tensor_batch_obs = torch.FloatTensor(batch_obs)
            tensor_batch_obs_prime = torch.FloatTensor(batch_obs_prime)
            tensor_batch_action = torch.LongTensor(batch_action)
            tensor_batch_reward = torch.FloatTensor(batch_reward)
            tensor_batch_terminated = torch.FloatTensor(batch_terminated)

            with torch.no_grad():
                q_prime = self.target_net(tensor_batch_obs_prime)
                max_prime = torch.max(q_prime, dim=1).values
                y = tensor_batch_reward + self.gamma * max_prime * (1 - tensor_batch_terminated)

            q = self.policy_net(tensor_batch_obs)
            q = q.gather(1, tensor_batch_action.unsqueeze(1)).squeeze(1)

            self.optimizer.zero_grad()
            loss = F.huber_loss(q, y)
            loss.backward()
            self.optimizer.step()

    def update_target(self, steps):
        if steps % self.update_frequency == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_end:
            self.epsilon = self.epsilon * self.epsilon_decay

    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        weights = torch.load(path)
        self.policy_net.load_state_dict(weights)
        self.target_net.load_state_dict(weights)

#agent = DQNAgent(8, 4, 5e-4, 0.99, 1.0, 0.05, 0.995, 128, 100000, 64)