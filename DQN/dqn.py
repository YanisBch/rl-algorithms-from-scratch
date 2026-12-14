import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from common.policies import epsilon_greedy_policy
import copy
from collections import deque
import random

N = 1000

# Initialize qnetwork
qnetwork = nn.Sequential(
    nn.Linear(8, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, 4)
)

criterion = nn.HuberLoss(reduction='mean', delta=1.0)
optimizer = optim.Adam(qnetwork.parameters(), lr=0.001)

# Initialize target network
target_network = copy.deepcopy(qnetwork)

# Initialize buffer
replay_buffer = deque(max_len=N)

env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0, enable_wind=False, wind_power=15.0, turbulence_power=1.5, render_mode="human")
observation, info = env.reset()

state_tensor = torch.FloatTensor(observation)
        
epsilon = 1
gamma = 0.98
reward_list = []
step = 0

# Training Loop
episode = True
while episode:

    observation_prime, info = env.reset()
    
    episode_over = True
    
    while not episode_over:
        
        step += 1
        
        observation = observation_prime
        
        if len(replay_buffer) < 1000:
            action = env.action_space.sample()
            
            observation_prime, reward, terminated, truncated, info = env.step(action)
            replay_buffer.append((observation, action, reward,  observation_prime))
        else:
            action = env.action_space.sample()
                        
            observation_prime, reward, terminated, truncated, info = env.step(action)
            replay_buffer.append((observation, action, reward,  observation_prime, terminated))
            
            # Trainning
            if step % 5 == 0:
                batch = random.sample(replay_buffer, 64)
                
                batch_obs, batch_action, batch_reward,  batch_obs_prime, batch_terminated = zip(*batch)
                
                # Convert into tensors
                tensor_batch_obs = torch.FloatTensor(batch_obs)
                tensor_batch_obs_prime = torch.FloatTensor(batch_obs_prime)
                tensor_batch_action = torch.LongTensor(batch_action)
                tensor_batch_reward = torch.FloatTensor(batch_reward)
                tensor_batch_terminated = torch.FloatTensor(batch_terminated)
                
                # Compute target y
                with torch.no_grad():
                    q_prime = target_network(tensor_batch_obs_prime)
                    max_prime = torch.max(q_prime, dim=1).values
                    y = tensor_batch_reward + gamma * max_prime * (1 - tensor_batch_terminated)
                
                # Compute prediction
                q_all = qnetwork(tensor_batch_obs)
                q_sa = q_all.gather(1, tensor_batch_action.unsqueeze(1)).squeeze(1)
                
                # MAJ of the weight
                optimizer.zero_grad()
                loss = criterion(q_sa, y)
                loss.backward()
                optimizer.step()
                
            
            
        episode_over = terminated or truncated

        nb_episode -= 1 
        
        if nb_episode == 0:
            episode = False
        
        print("Training n°: " + str(nb_episode))
        
    env.close()

