import random

import numpy as np


def set_seed(seed, env=None):
    """Fixes the random seeds of `random`, NumPy and, optionally, a Gymnasium environment.

    Args:
        seed (int): The seed to apply.
        env: Optional Gymnasium environment. If given, its reset and action
            space sampling are seeded too.

    Returns:
        The `(observation, info)` pair returned by `env.reset(seed=seed)`, or
        `None` if no environment is given.
    """
    random.seed(seed)
    np.random.seed(seed)
    if env is not None:
        env.action_space.seed(seed)
        return env.reset(seed=seed)
    return None
