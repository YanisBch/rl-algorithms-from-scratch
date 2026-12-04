import gymnasium as gym
import numpy as np
import random as random

# Limite translation

def transform_observation(observations, 
                          min_x, max_x, 
                          min_cart_velo, max_cart_velo,
                          min_pole_angle, max_pole_angle,
                          min_pole_velocity, max_pole_velocity, nb_interval):
    """Discretizes a continuous state from the CartPole environment for Q-Learning.

    A Q-table can only store a finite number of states. However, with
    four continuous observation variables, there is an infinite number of possible
    states. This function solves this issue by grouping nearby values into the
    same bin to convert the continuous state into discrete indices
    usable in a Q-table.

    Args:
        observations (list | np.ndarray): A 4-element continuous state vector
          [cart_position, cart_velocity, pole_angle, pole_angular_velocity].
        min_x (float): Minimum bound for the cart position.
        max_x (float): Maximum bound for the cart position.
        min_cart_velo (float): Minimum bound for the cart velocity.
        max_cart_velo (float): Maximum bound for the cart velocity.
        min_pole_angle (float): Minimum bound for the pole angle (in radians).
        max_pole_angle (float): Maximum bound for the pole angle (in radians).
        min_pole_velocity (float): Minimum bound for the pole angular velocity.
        max_pole_velocity (float): Maximum bound for the pole angular velocity.
        nb_interval (int): Number of intervals (bins) used to discretize each
          variable.

    Returns:
        list[int]: A list of 4 integers ranging from `0` to `nb_interval - 1`,
            representing the discrete bin indices for each variable.
    """
    
    # Create bin thresholds
    position_x = np.linspace(min_x, max_x, nb_interval+1)[1:-1]
    cart_velo = np.linspace(min_cart_velo, max_cart_velo, nb_interval+1)[1:-1]
    pole_angle = np.linspace(min_pole_angle, max_pole_angle, nb_interval+1)[1:-1]
    pole_velocity = np.linspace(min_pole_velocity, max_pole_velocity, nb_interval+1)[1:-1]
    # Convert continuous values to discrete bin indices
    discrete_position = np.digitize(observations[0], position_x)
    discrete_cart_velo = np.digitize(observations[1], cart_velo)
    discrete_pole_angle = np.digitize(observations[2], pole_angle)
    discrete_pole_velo = np.digitize(observations[3], pole_velocity)
    
    return (discrete_position, discrete_cart_velo, discrete_pole_angle, discrete_pole_velo)

def tuple_to_index(observation_discrete):
    """Converts a 4D discrete state tuple into a single flat 1D index.

    Args:
        observation_discrete (Sequence[int]): A 4-element sequence of discrete bin indices 
        `[pos_idx, vel_idx, angle_idx, ang_vel_idx]`, where each index is in the range `0` to `3`.

    Returns:
        int: A single index in the range `0` to `255.
    """
    return np.ravel_multi_index(observation_discrete, (4,4,4,4))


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


def epsilon_greedy_policy(Qtable, state, epsilon):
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

env = gym.make('CartPole-v1', render_mode="human")

# The CartPole environment: balance a pole on a moving cart
# - Simple but not trivial
# - Fast training
# - Clear success/failure criteria

observation, info = env.reset()

episode_over = False
total_reward = 0


while not episode_over:
    #Choose an action: 0 = push cart left, 1 = push cart right
    action = env.action_space.sample()  # Random action for now - real agents will be smarter!
    
    # Take the action and see what happens
    observation, reward, terminated, truncated, info = env.step(action)
    print(observation)
    # reward: +1 for each step the pole stays upright
    # terminated: True if pole falls too far (agent failed)
    # truncated: True if we hit the time limit (500 steps)

    total_reward += reward
    #episode_over = terminated or truncated

print(f"Episode finished! Total reward: {total_reward}")
env.close()
  