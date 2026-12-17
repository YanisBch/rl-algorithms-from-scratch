import gymnasium as gym
import torch
from common.plotting import moving_average, graph_reward_per_episode
import numpy as np

from DQN.DQNAgent import DQNAgent

BUFFER_SIZE = 100000
NB_EPISODES = 500
LR = 0.001
GAMMA = 0.99
WARMUP = 1000
HIDDEN_SIZE = 128
RENDER_MODE = None
BATCH_SIZE = 64
TRAIN_FREQ = 5
TARGET_UPDATE_FREQ = 1000
EPSILON_DECAY = 0.995
EPSILON_END = 0.05
SAVE_PATH = "dqn_lunar_best_2.pt"

env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0, enable_wind=False, wind_power=15.0, turbulence_power=1.5, render_mode=RENDER_MODE)

agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, LR, GAMMA, 1.0,
    EPSILON_END, EPSILON_DECAY, HIDDEN_SIZE, BUFFER_SIZE, BATCH_SIZE, WARMUP, TARGET_UPDATE_FREQ)
# Initialize qnetwork


reward_list = []
step = 0
best_moving_average = -100000
nb_episodes = NB_EPISODES

# Training Loop
episode = True
while episode:
    observation_prime, info = env.reset()
    total_reward = 0

    episode_over = False
    while not episode_over:
        
        step += 1
        observation = observation_prime
        action = agent.select_action(observation)
        observation_prime, reward, terminated, truncated, info = env.step(action)
        agent.store(observation, action, reward, observation_prime, terminated)

        if step % TRAIN_FREQ == 0:
            agent.learn()
        
        agent.update_target(step)

        total_reward += reward
        episode_over = terminated or truncated
        
    if nb_episodes < NB_EPISODES - 100:
        temp_moving_average = np.mean(reward_list[-100:])
        if temp_moving_average > best_moving_average:
            best_moving_average = temp_moving_average
            torch.save(agent.policy_net.state_dict(), SAVE_PATH)
            print(f'New best moving average: {best_moving_average}')

    agent.decay_epsilon()
    reward_list.append(total_reward)
    nb_episodes -= 1 
        
    if nb_episodes == 0:
        episode = False

    if nb_episodes % 25 == 0:
        print(f"Training n°: {nb_episodes}, Total Reward: {total_reward}, Epsilon: {agent.epsilon}")

mv_average = moving_average(10, reward_list)
graph_reward_per_episode(reward_list, mv_average, 10,"test_DQN_2")

env.close()

