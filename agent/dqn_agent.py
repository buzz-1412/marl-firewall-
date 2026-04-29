import torch
import torch.nn as nn
import numpy as np
import random

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class DQNAgentModule:
    """
    Main Decision Module for the DQN Agent. Provides structured outputs.
    """
    def __init__(self, state_dim, action_dim, lr=1e-3):
        self.policy_net = DQN(state_dim, action_dim)
        self.target_net = DQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.action_dim = action_dim

    def select_action(self, state, epsilon, mask=None):
        if random.random() < epsilon:
            # Masked random selection
            if mask is not None:
                allowed_indices = [i for i, m in enumerate(mask) if m]
                return random.choice(allowed_indices) if allowed_indices else 0
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                state_t = torch.tensor(state, dtype=torch.float32)
                q_values = self.policy_net(state_t)
                
                if mask is not None:
                    # Apply large negative constant to masked actions
                    mask_t = torch.tensor(mask, dtype=torch.bool)
                    q_values[~mask_t] = -1e9
                    
                return int(torch.argmax(q_values).item())

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
