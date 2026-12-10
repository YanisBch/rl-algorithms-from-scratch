import numpy as np
import matplotlib.pyplot as plt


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
