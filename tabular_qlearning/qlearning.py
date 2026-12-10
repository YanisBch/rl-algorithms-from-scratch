import gymnasium as gym
import numpy as np

from common.plotting import moving_average, graph_reward_per_episode
from common.policies import epsilon_greedy_policy
from tabular_qlearning.discretization import BOUNDS, transform_observation, tuple_to_index, initialize_q_table
from common.seeding import set_seed


def training(actualization, alpha, nb_episode, nb_interval_per_var, file_name, seed):
    

    env = gym.make('CartPole-v1')
    # The CartPole environment: balance a pole on a moving cart
    # - Simple but not trivial
    # - Fast training
    # - Clear success/failure criteria

    epsilon = 1
    qtable = initialize_q_table(nb_interval_per_var**4, 2)
    reward_list = []

    # Training Loop
    observation, info = set_seed(seed=seed, env=env)
    episode = True
    while episode:
        if reward_list:
            observation, info = env.reset()
        
        reward = 0
        episode_over = False
        total_reward = 0
        while not episode_over:
            
            state = tuple_to_index(transform_observation(observation, BOUNDS, nb_interval_per_var), nb_interval_per_var)
            # Choose action random or qtable    
            action = epsilon_greedy_policy(qtable, state, epsilon, env)
            
            observation, reward, terminated, truncated, info = env.step(action)
            
            # reward: +1 for each step the pole stays upright
            if terminated:
                target = reward
            else:
                target = reward + actualization * np.max(qtable[tuple_to_index(transform_observation(observation, BOUNDS, nb_interval_per_var), nb_interval_per_var)])
            
            
            td_error = target - qtable[state][action]
            qtable[state][action] += alpha * td_error
            total_reward += reward
            
            episode_over = terminated or truncated

        reward_list.append(total_reward)
        
        if epsilon > 0.05:
            epsilon -= 9.5e-5
        
        if alpha > 0.005:
            alpha -= 4.5e-6
            
        nb_episode -= 1 
        
        if nb_episode == 0:
            episode = False
        
        print("Training n°: " + str(nb_episode))
        
    env.close()
    
    moving_average_calc = moving_average(100, reward_list)
    np.save("tabular_qlearning/train/" + file_name + ".npy", qtable)
    graph_reward_per_episode(reward_list, moving_average_calc, filename=file_name)
    
    print("Reward mean of the 500 last episodes :" + str(sum(reward_list[-500:])/500))
