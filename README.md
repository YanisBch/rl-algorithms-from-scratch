# rl-algorithms-from-scratch

Implémentations pédagogiques d'algorithmes d'apprentissage par renforcement, écrites sans bibliothèque de RL, avec NumPy puis PyTorch. Le but est de comprendre chaque algorithme en le codant soi-même, puis de le mesurer sur des environnements Gymnasium avec un protocole commun.

## Sommaire

- [Installation](#installation)
- [Méthodologie d'évaluation](#methodologie-devaluation)
- [Algorithmes](#algorithmes)
  - [Programmation dynamique](#programmation-dynamique)
  - [Monte Carlo](#monte-carlo)
  - [Q-learning tabulaire](#q-learning-tabulaire)
  - [SARSA](#sarsa)
  - [DQN](#dqn)
  - [REINFORCE, A2C et PPO](#reinforce-a2c-et-ppo)
  - [TD3 et SAC](#td3-et-sac)
- [Structure du dépôt](#structure-du-depot)
- [Références](#references)

<a id="installation"></a>
## Installation

Python 3.10 ou plus récent est recommandé.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Les versions sont figées dans `requirements.txt` (gymnasium 1.4.0, numpy 2.5.5).

<a id="methodologie-devaluation"></a>
## Méthodologie d'évaluation

Chaque algorithme est mesuré de la même façon, pour que les résultats soient comparables :

- **Évaluation gloutonne** : après l'entraînement, la politique est jouée avec ε = 0, sans apprentissage, sur 100 épisodes. La moyenne de ces épisodes est la mesure principale.
- **Plusieurs graines** : chaque configuration est entraînée avec plusieurs graines aléatoires indépendantes. Le résultat est donné en moyenne ± écart-type sur ces entraînements.
- **Seuil de réussite** : sur CartPole-v1, une moyenne supérieure ou égale à 475 sur 100 épisodes d'évaluation.
- **Courbes** : la récompense brute par épisode est tracée en fond, et la moyenne glissante sur 100 épisodes en courbe principale, car la valeur brute est très bruitée.

<a id="algorithmes"></a>
## Algorithmes

Chaque algorithme a son propre dossier et son README, qui contient son utilisation, ses résultats et ses limites.

<a id="programmation-dynamique"></a>
### Programmation dynamique

Évaluation de politique, itération de politique et itération de valeur, avec un modèle connu de l'environnement.
Environnements prévus : GridWorld, FrozenLake.
Statut : à faire.

<a id="monte-carlo"></a>
### Monte Carlo

Prédiction et contrôle Monte Carlo avec ε-greedy, à partir d'épisodes complets.
Environnement prévu : Blackjack.
Statut : à faire.

<a id="q-learning-tabulaire"></a>
### Q-learning tabulaire

Apprentissage par différence temporelle hors politique, avec une table Q et des observations continues discrétisées.
Environnement : CartPole-v1.
Statut : en cours. Voir [`tabular_qlearning/README.md`](tabular_qlearning/README.md).

<a id="sarsa"></a>
### SARSA

Variante sur politique du Q-learning : la mise à jour utilise l'action réellement choisie au tour suivant.
Environnements prévus : CliffWalking, Taxi.
Statut : à faire.

<a id="dqn"></a>
### DQN

Q-learning avec un réseau de neurones à la place de la table, un replay buffer et un target network.
Environnements prévus : CartPole-v1, LunarLander.
Statut : à faire.

<a id="reinforce-a2c-et-ppo"></a>
### REINFORCE, A2C et PPO

Méthodes de gradient de politique, puis acteur-critique, puis PPO avec ratio clippé.
Environnements prévus : CartPole-v1, LunarLander.
Statut : à faire.

<a id="td3-et-sac"></a>
### TD3 et SAC

Contrôle continu avec double critique pour TD3, et régularisation par l'entropie pour SAC.
Environnement prévu : Pendulum.
Statut : à faire.

<a id="structure-du-depot"></a>
## Structure du dépôt

```
.
├── tabular_qlearning/
│   ├── README.md        # résultats, limites et utilisation du Q-learning
│   ├── cartpole.py      # entraînement, évaluation et tracé
│   └── train/           # tables Q sauvegardées (.npy)
├── requirements.txt
└── README.md
```

<a id="references"></a>
## Références

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2e édition, 2018)
- [Documentation Gymnasium](https://gymnasium.farama.org)
- [OpenAI Spinning Up](https://spinningup.openai.com)
- [CleanRL](https://github.com/vwxyzjn/cleanrl)

## Licence

À compléter.
