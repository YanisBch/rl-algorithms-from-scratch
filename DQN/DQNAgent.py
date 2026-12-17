import random

import numpy as np
import torch
from torch import optim

from network import QNetwork
from replay_buffer import ReplayBuffer

class DQNAgent:

    def __init__(self, state_dim, action_dim, lr, gamma, epsilon_start, epsilon_end, epsilon_decay, hidden_size, buffer_size, batch_size):
        self.action_dim = action_dim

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

    def select_action(self, state):
        rand = random.random()
        if self.epsilon > rand:
            return random.randrange(self.action_dim)
        else:
            tensor_state = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                values = self.policy_net(tensor_state)
                return torch.argmax(values, dim=1).item()

    def store(self, state, action, reward, next_state, terminated):
        self.replay_buffer.add((state, action, reward, next_state, terminated))


#agent = DQNAgent(8, 4, 5e-4, 0.99, 1.0, 0.05, 0.995, 128, 100000, 64)