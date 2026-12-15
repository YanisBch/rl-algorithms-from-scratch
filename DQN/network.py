import torch.nn as nn

class QNetwork(nn.Module):
    
    def __init__(self, hidden_size,  obs_size, n_actions):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions))
        
        
    def forward(self, obs):
        return self.network(obs)