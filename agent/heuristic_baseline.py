class HeuristicAgent:
    """
    Layer 2 Baseline implementing dynamic sliding window thresholds.
    Outputs structured joint actions matching the RL Agent format.
    Tuned for higher sensitivity and stronger baseline comparison.
    """
    def __init__(self, spike_threshold=1.2, severe_threshold=1.8, critical_threshold=2.5):
        self.spike_threshold = spike_threshold
        self.severe_threshold = severe_threshold
        self.critical_threshold = critical_threshold

    def select_action(self, state):
        """
        state vector: [pps, bps, entropy, tcp_ratio, udp_ratio, load, delta_pps, delta_entropy, short_avg, long_avg]
        """
        pps = state[0]
        tcp_ratio = state[3]
        udp_ratio = state[4]
        long_avg_pps = state[9]

        throttle_level = 0
        protocol_target = 0 # 0=ALL, 1=TCP, 2=UDP
        
        # Avoid exploding ratios if long_avg is zero or very small
        baseline = max(long_avg_pps, 100.0) 
        ratio = pps / baseline

        # Determine throttle level based on spike intensity (more sensitive)
        if ratio > self.critical_threshold and pps > 2000:
            throttle_level = 3
        elif ratio > self.severe_threshold and pps > 1000:
            throttle_level = 2
        elif ratio > self.spike_threshold and pps > 500:
            throttle_level = 1

        # Determine protocol target based on packet ratios
        if throttle_level > 0:
            if tcp_ratio > 0.6:
                protocol_target = 1 # Target TCP
            elif udp_ratio > 0.6:
                protocol_target = 2 # Target UDP
            else:
                protocol_target = 0 # Target ALL

        return {"throttle_level": throttle_level, "protocol_target": protocol_target}
