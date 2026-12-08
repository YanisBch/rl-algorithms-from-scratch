import gymnasium as gym
import numpy as np
import random as random
import matplotlib.pyplot as plt

# BOUNDS = (min_x, max_x, min_cart_velo, max_cart_velo, min_pole_angle, max_pole_angle, min_pole_velocity, max_pole_velocity)
BOUNDS = (-4.8, 4.8, -3, 3, -0.418, 0.418, -2, 2)

def transform_observation(observations, BOUNDS, nb_interval):
    """Discretizes a continuous CartPole observation into discrete bin indices.

    Maps each of the 4 continuous state variables into one of `nb_interval`
    uniformly spaced bins defined by `bounds`, enabling finite-state lookup
    in a tabular Q-table. Values outside the specified bounds are clipped
    into the outermost bins (`0` or `nb_interval - 1`).

    Args:
        observations: 4-element continuous state vector ordered as
            `[cart_position, cart_velocity, pole_angle, pole_angular_velocity]`.
        bounds: 8-element sequence defining the min/max clipping ranges for
            each variable in pairs: `(min_x, max_x, min_cart_velo,
            max_cart_velo, min_pole_angle, max_pole_angle, min_pole_velocity,
            max_pole_velocity)`.
        nb_interval: Number of discrete intervals (bins) per state variable.

    Returns:
        A 4-tuple of integers `(discrete_position, discrete_cart_velo,
        discrete_pole_angle, discrete_pole_velo)`, each in `[0, nb_interval - 1]`.
    """
    
    # Create bin thresholds
    position_x = np.linspace(BOUNDS[0], BOUNDS[1], nb_interval+1)[1:-1]
    cart_velo = np.linspace(BOUNDS[2], BOUNDS[3], nb_interval+1)[1:-1]
    pole_angle = np.linspace(BOUNDS[4], BOUNDS[5], nb_interval+1)[1:-1]
    pole_velocity = np.linspace(BOUNDS[6], BOUNDS[7], nb_interval+1)[1:-1]
    # Convert continuous values to discrete bin indices
    discrete_position = np.digitize(observations[0], position_x)
    discrete_cart_velo = np.digitize(observations[1], cart_velo)
    discrete_pole_angle = np.digitize(observations[2], pole_angle)
    discrete_pole_velo = np.digitize(observations[3], pole_velocity)
    
    return (discrete_position, discrete_cart_velo, discrete_pole_angle, discrete_pole_velo)

def tuple_to_index(observation_discrete, nb_interval_per_var):
    """Converts a 4D discrete state tuple into a single flat 1D index.

    Args:
        observation_discrete (Sequence[int]): A 4-element sequence of discrete bin indices 
        `[pos_idx, vel_idx, angle_idx, ang_vel_idx]`, where each index is in the range `0` to `3`.

    Returns:
        int: A single index in the range `0` to `255.
    """
    return np.ravel_multi_index(observation_discrete, (nb_interval_per_var, nb_interval_per_var, nb_interval_per_var, nb_interval_per_var))


def initialize_q_table(state_space, action_space):
    """Initializes the Q-table with zeros for all state-action pairs.

    Creates a 2D matrix where rows correspond to possible discrete states and
    columns correspond to available actions.

    Args:
        state_space (int): Total number of discrete states in the environment.
        action_space (int): Total number of possible actions the agent can
        take.numpy.ravel_multi_index

    Returns:
        np.ndarray: A 2D array of shape `(state_space, action_space)` filled
            with zeros.
    """
    Qtable = np.zeros((state_space, action_space))
    return Qtable


def epsilon_greedy_policy(Qtable, state, epsilon, env):
    """Selects an action using an epsilon-greedy exploration-exploitation strategy.

    Args:
        Qtable (np.ndarray): The Q-table mapping states to action values.
        state (tuple[int, ...]): The tuple of indices used to look up Q-values.
        epsilon (float): Exploration rate between `0.0` and `1.0`.

    Returns:
        int: The selected action index to execute in the environment.
    """
    random_int = random.uniform(0,1)
    if random_int > epsilon:
        action = np.argmax(Qtable[state])
    else:
        action = env.action_space.sample()
    return action

def graph_reward_per_episode(reward_list, moving_average):
    """Plot the cumulative reward obtained in each training episode.

    Args:
        reward_list: A sequence  of numerical values where each element represents the total reward
        for a single episode, ordered chronologically starting from episode 1.

    Returns:
        None. Displays the rendered Matplotlib figure directly.
        
    """
    
import matplotlib.pyplot as plt


def graph_reward_per_episode(reward_list, moving_average, filename):
    """Plot the cumulative reward and its 100-episode moving average, then save the figure.

    Args:
        reward_list: A sequence of numerical values where each element represents
            the total reward for a single episode.
        moving_average: A 1D sequence or NumPy array containing the moving average
            values computed over a 100-episode window.
        filename: A string specifying the file path where the rendered Matplotlib
            figure will be saved. Defaults to "reward_per_episode.png".

    Returns:
        None. Saves the rendered Matplotlib figure directly to ``filename`` and
        closes the plot to free memory.
    """
    n = len(reward_list)
    episodes = range(1, n + 1)
    ma_episodes = range(100, n + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(
        episodes,
        reward_list,
        label="Total Reward per Episode",
        color="lightsteelblue",
        linewidth=1
    )

    plt.plot(
        ma_episodes,
        moving_average,
        label="Moving Average (100 episodes)",
        color="darkblue",
        linewidth=2
    )

    plt.title("Total Reward per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    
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
    
def moving_average(window, reward_list):
    """Compute the simple moving average over a sequence of rewards.

    Args:
        window: An integer specifying the number of consecutive episodes
            included in each averaging window.
        reward_list: A sequence of numerical values representing the total
            reward obtained in each episode.

    Returns:
        A 1D NumPy array of length ``len(reward_list) - window + 1`` containing
        the moving average values computed over valid overlapping windows.
    """
    kernel = np.ones(window) / window
    moving_average = np.convolve(reward_list, kernel, mode='valid')
    return moving_average

def training(actualization, alpha, nb_episode, nb_interval_per_var, file_name):

    env = gym.make('CartPole-v1')
    # The CartPole environment: balance a pole on a moving cart
    # - Simple but not trivial
    # - Fast training
    # - Clear success/failure criteria

    epsilon = 1
    qtable = initialize_q_table(nb_interval_per_var**4, 2)
    reward_list = []

    # Training Loop
    observation, info = env.reset()
    episode = True
    while episode:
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
            epsilon -= 9.5e-4
            
        nb_episode -= 1 
        
        if nb_episode == 0:
            episode = False
        
        print("Training n°: " + str(nb_episode))
        
    env.close()
    
    moving_average_calc = moving_average(100, reward_list)
    np.save("tabular_qlearning/train/" + file_name + ".npy", qtable)
    graph_reward_per_episode(reward_list, moving_average_calc, filename=file_name)
    
    print("Reward mean of the 500 last episodes :" + str(sum(reward_list[-500:])/500))
    
def evaluate_policy(qtable, nb_interval_per_var, n_episodes=100):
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
    
    reward_list = []
    
    while n_episodes != 0:
        total_reward = 0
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
    return sum(reward_list)/len(reward_list)

#training(0.95, 0.05, 1000, 6, "alpha_05_interval_6")
#training(0.98, 0.02, 10000, 8, "actualization_098_alpha_002_interval_8")
training(0.98, 0.05, 10000, 10, "actualization_098_alpha_05_interval_10")
#qtable_test(np.load("tabular_qlearning/train/actualization_098_alpha_002_interval_8.npy"), 8)

#print("Evaluation pour alpha 0.05 et 8 interval par variable: " + str(evaluate_policy(np.load("tabular_qlearning/train/actualization_098_alpha_002_interval_8.npy"), 8, 100)))
#print("Evaluation pour alpha 0.05 et 6 interval par variable: " + str(evaluate_policy(np.load("tabular_qlearning/train/alpha_05_interval_6.npy"), 6, 100)))






    
  