class ActionMapper:
    """
    Translates structured MARL actions into discrete indices for the single-agent DQN,
    and vice-versa.
    
    Throttle Level: [0, 1, 2, 3]
    Protocol Target: [0: ALL, 1: TCP, 2: UDP]
    """
    
    def __init__(self):
        self.num_throttle_levels = 4
        self.num_protocols = 3
        self.total_actions = self.num_throttle_levels * self.num_protocols
        
        # Build mappings
        self.idx_to_tuple = {}
        self.tuple_to_idx = {}
        
        idx = 0
        for t in range(self.num_throttle_levels):
            for p in range(self.num_protocols):
                self.idx_to_tuple[idx] = (t, p)
                self.tuple_to_idx[(t, p)] = idx
                idx += 1
                
    def get_structured_action(self, action_idx):
        return self.idx_to_tuple[action_idx]
        
    def get_discrete_index(self, throttle_level, protocol_target):
        # throttle_level: 0, 1, 2, 3, 4
        # protocol_target: 0=ALL, 1=TCP, 2=UDP
        # Maps 5 levels * 3 targets = 15 actions
        return throttle_level * 3 + protocol_target
        
    def get_total_actions(self):
        return self.total_actions
