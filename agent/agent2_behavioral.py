import torch
import torch.nn as nn
from .dqn_agent import DQNAgentModule

class BehavioralAgent(DQNAgentModule):
    """
    Agent 2: Handles the 'Intensity' of the response.
    Input: [pps, load, delta_pps, growth_rate, urgency]
    Output: Throttle Levels (0, 1, 2, 3, 4)
    """
    def __init__(self, state_dim=5, action_dim=5, lr=1e-3):
        super().__init__(state_dim, action_dim, lr=lr)
        
    def get_local_state(self, global_state):
        # Extract [pps, load, delta_pps, short_avg, urgency]
        return global_state[[0, 5, 6, 8, 10]]
