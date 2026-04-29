from .action_mapper import ActionMapper

class ActionDecoder:
    """
    Decodes the raw 1D action index from the DQN into the structured 2D decisions.
    """
    def __init__(self):
        self.mapper = ActionMapper()

    def decode(self, action_idx):
        """
        Maps [0..14] to {throttle_level, protocol_target}
        """
        # throttle_level: 0, 1, 2, 3, 4
        # protocol_target: 0=ALL, 1=TCP, 2=UDP
        t_level = action_idx // 3
        p_target = action_idx % 3
        
        return {
            "throttle_level": t_level,
            "protocol_target": p_target
        }
