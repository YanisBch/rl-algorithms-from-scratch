import gymnasium as gym

from common.policies import epsilon_greedy_policy
from tabular_qlearning.discretization import BOUNDS, transform_observation, tuple_to_index
from common.seeding import set_seed
from numpy import std
import torch
import torch.nn as nn


def qtable_test(qtable, nb_interval_per_var):
    env = gym.make('CartPole-v1', render_mode="human")
    
    observation, info = env.reset()
    episode_over = False
    while not episode_over:
        state = tuple_to_index(transform_observation(observation, BOUNDS, nb_interval_per_var), nb_interval_per_var)
        # Choose action random or qtable    
        action = epsilon_greedy_policy(qtable, state, 0, env)
                
        observation, reward, terminated, truncated, info = env.step(action)
        
        episode_over = terminated or truncated
        
def qnetwork_test(qnetwork, network_weight):
    env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0, enable_wind=False, wind_power=15.0, turbulence_power=1.5, render_mode="human")
    observation, info = env.reset()
    
    state_dict = torch.load(network_weight)
    qnetwork.load_state_dict(state_dict)
    qnetwork.eval()
        
    episode_over = False
    while not episode_over:
        # Choose action random or qtable
        with torch.no_grad():    
            action = torch.max(qnetwork(torch.FloatTensor(observation)), dim=0).indices.item()
                
        observation, reward, terminated, truncated, info = env.step(action)
        
        episode_over = terminated or truncated
        
    env.close()
    
        
def evaluate_policy(qtable, nb_interval_per_var, seed, n_episodes=100):
    """Evaluates a trained Q-table policy greedily on the CartPole-v1 environment.

    Runs a fixed number of evaluation episodes with exploration disabled
    (epsilon = 0) and computes the mean cumulative reward across all episodes.

    Args:
        qtable: Trained Q-value lookup table of shape (num_states, num_actions).
        nb_interval_per_var: Number of discretization bins used per state
            variable when mapping continuous observations to discrete indices.
        n_episodes: Number of evaluation episodes to run. Defaults to 100.

    Returns:
        Mean total reward achieved per episode across the evaluation run.
    """
    env = gym.make('CartPole-v1')
    observation, info = set_seed(seed, env)
    
    reward_list = []
    
    while n_episodes != 0:
        total_reward = 0
        
        if reward_list:
            observation, info = env.reset()
        episode_over = False
        while not episode_over:
            state = tuple_to_index(transform_observation(observation, BOUNDS, nb_interval_per_var), nb_interval_per_var)
            # Choose action random or qtable    
            action = epsilon_greedy_policy(qtable, state, 0, env)
                    
            observation, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            
            episode_over = terminated or truncated
            
        reward_list.append(total_reward)
        n_episodes -= 1
    env.close()
    
    metrics = {'seed': seed, 'mean_reward': sum(reward_list)/len(reward_list), 'std_reward': float(std(reward_list)),
               'min_reward': min(reward_list), 'max_reward': max(reward_list), 'success_rate': reward_list.count(500) / len(reward_list)}
    return metrics


qnetwork = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 4)
)

weight = "dqn_lunar_best.pt"
qnetwork_test(qnetwork, weight)
