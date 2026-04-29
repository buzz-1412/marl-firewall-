import torch
import torch.nn as nn
from .dqn_agent import DQNAgentModule

class ProtocolAgent(DQNAgentModule):
    """
    Agent 3: Handles the 'Surgical Targeting' of the response.
    Input: [tcp_ratio, udp_ratio, proto_shift, proto_dominance]
    Output: Protocol Target (ALL=0, TCP=1, UDP=2)
    """
    def __init__(self, state_dim=4, action_dim=3, lr=5e-4):
        # Slightly lower LR as precision targeting is more sensitive to noise
        super().__init__(state_dim, action_dim, lr=lr)
        
    def get_local_state(self, global_state):
        # Extract [tcp_ratio, udp_ratio, proto_shift, proto_dominance]
        return global_state[[3, 4, 11, 12]]
