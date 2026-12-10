import numpy as np

from common.evaluation import evaluate_policy, qtable_test
from tabular_qlearning.qlearning import training

SEED_TRAINING = [i for i in range(1, 26)]
SEED_EVALUATION = 1000

if __name__ == "__main__":
    evaluation = []
    for seed in SEED_TRAINING:
        training(0.98, 0.05, 10000, 10, "actualization_098_alpha_05_interval_10_seed_" + str(seed), seed)
        
    for seed in SEED_TRAINING:
        qtable = np.load("tabular_qlearning/train/actualization_098_alpha_05_interval_10_seed_" + str(seed) + ".npy")
        evaluation.append(evaluate_policy(qtable, 10, SEED_EVALUATION, n_episodes=100))
    print(evaluation)

