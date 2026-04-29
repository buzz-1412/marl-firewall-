class Simulator:
    """
    Upgraded simulation tracking system metrics based on structured actions.
    Supports Throttle Levels [0..4] and Protocol Targets [0=ALL, 1=TCP, 2=UDP].
    
    ITERATION 4 FIXES (Physics Realism):
    - L4 uses volumetric BPF filtering (low CPU cost), not DPI
    - DPI multiplier bypassed at L3+ (high-rate drops skip inspection)
    - Base idle load reduced to 10% (realistic datacenter IDS)
    """
    BASE_IDLE_LOAD = 10.0  # Realistic datacenter idle (was 20.0)
    
    def __init__(self, load_threshold=80.0, capacity_pps=10000.0):
        self.load = self.BASE_IDLE_LOAD
        self.latency = 5.0
        self.packet_loss = 0.01
        self.capacity_pps = capacity_pps
        self.load_threshold = load_threshold
        
    def reset(self):
        self.load = self.BASE_IDLE_LOAD
        self.latency = 5.0
        self.packet_loss = 0.01
        return self._get_status()

    def _get_status(self):
        return {
            "load": self.load,
            "latency": self.latency,
            "packet_loss": self.packet_loss,
            "is_unstable": self.load > 95.0
        }

    def apply_dynamics(self, base_features, structured_action):
        """
        base_features: [pps, bps, unique_ips, tcp_ratio, udp_ratio]
        structured_action: dict with 'throttle_level' and 'protocol_target'
        """
        pps_in = base_features[0]
        tcp_ratio = base_features[3]
        udp_ratio = base_features[4]
        
        t_level = structured_action["throttle_level"]
        p_target = structured_action["protocol_target"]
        
        drop_rate = 0.0
        action_cost_scale = 0.0
        
        if t_level == 1:
            drop_rate = 0.2
            action_cost_scale = 0.2
        elif t_level == 2:
            drop_rate = 0.5
            action_cost_scale = 0.5
        elif t_level == 3:
            drop_rate = 0.8
            action_cost_scale = 0.8
        elif t_level == 4:
            # Volumetric BPF filter — very cheap CPU, massive drop
            drop_rate = 0.97
            action_cost_scale = 0.3
            
        # Target multiplier + DPI cost
        # DPI inspection only applies at lower levels (L1-L2) where we
        # actually inspect packets. L3+ uses pattern-match hardware offload.
        target_multiplier = 1.0
        if p_target == 1: # TCP Only
            target_multiplier = tcp_ratio
            if t_level <= 2:
                action_cost_scale *= 1.2  # DPI cost only at inspection levels
        elif p_target == 2: # UDP Only
            target_multiplier = udp_ratio
            if t_level <= 2:
                action_cost_scale *= 1.2  # DPI cost only at inspection levels
            
        # Final effective drop rate
        effective_drop_rate = drop_rate * target_multiplier
        
        effective_pps = pps_in * (1.0 - effective_drop_rate)
        
        # Apply TCP Backoff: If we are throttling TCP specifically, benign TCP flows
        # will naturally reduce their sending rate (Congestion Control).
        backoff_factor = 1.0
        if p_target == 1 and effective_drop_rate > 0.1:
            backoff_factor = max(0.6, 1.0 - (effective_drop_rate * 0.5))
            
        final_effective_pps = effective_pps * backoff_factor
        load_change = (final_effective_pps / self.capacity_pps) * 100.0
        
        # System load decay
        throttling_penalty = action_cost_scale * 5.0 
        self.load = 0.7 * self.load + 0.3 * (self.BASE_IDLE_LOAD + load_change + throttling_penalty)
        self.load = max(0.0, min(100.0, self.load))
        
        if self.load > self.load_threshold:
            self.latency = 5.0 + (self.load - self.load_threshold) * 2.0
            self.packet_loss = min(1.0, 0.01 + (self.load - self.load_threshold) / 100.0)
        else:
            self.latency = 5.0
            self.packet_loss = 0.01
            
        status = self._get_status()
        status["action_cost"] = action_cost_scale * 10.0
        return status
