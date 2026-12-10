import numpy as np
import random as random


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
