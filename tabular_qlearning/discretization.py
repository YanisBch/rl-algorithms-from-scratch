import numpy as np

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
