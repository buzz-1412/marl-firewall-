import numpy as np

class TrafficSimulator:
    """
    Simulated environment representing system load and health during DDoS.
    - Load: Scaled linearly with incoming traffic.
    - Mitigation: Reduces load by dropping or throttling traffic.
    - Rewards: Based on system stability and throughput.
    """
    def __init__(self, load_threshold=80.0, capacity_pps=10000.0):
        self.load = 20.0 # Initial baseline load (CPU/Memory overhead)
        self.latency = 5.0 # ms
        self.packet_loss = 0.01 # 1% baseline loss
        self.capacity_pps = capacity_pps
        self.load_threshold = load_threshold
        
    def reset(self):
        self.load = 20.0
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

    def apply_dynamics(self, pps_in, action, is_attack=False):
        """
        Calculates the effect of traffic and mitigation on system health.
        - pps_in: Incoming packets per second from the loader/window.
        - action: Control signal from RL agent (0-3).
        """
        # 1. Action impacts (Mitigation effect)
        drop_rate = 0.0
        throttling_penalty = 0.0
        
        if action == 0: pass # No mitigation
        elif action == 1: drop_rate = 0.2 # 20% drop across the board
        elif action == 2: drop_rate = 0.5 # 50% drop
        elif action == 3: 
            # Aggressive protocol throttling (e.g., targeted TCP Syn throttling)
            drop_rate = 0.6 if is_attack else 0.1 # Very effective if attack matches, penalty otherwise
            throttling_penalty = 5.0 # CPU spike for deep packet inspection

        # 2. Update load
        effective_pps = pps_in * (1.0 - drop_rate)
        load_change = (effective_pps / self.capacity_pps) * 100.0
        
        # System decays towards baseline, but traffic pushes it up
        self.load = 0.7 * self.load + 0.3 * (20.0 + load_change + throttling_penalty)
        self.load = max(0.0, min(100.0, self.load))
        
        # 3. Queueing and Latency effects
        if self.load > self.load_threshold:
            self.latency = 5.0 + (self.load - self.load_threshold) * 2.0
            self.packet_loss = 0.01 + (self.load - self.load_threshold) / 100.0
        else:
            self.latency = 5.0
            self.packet_loss = 0.01
            
        return self._get_status()
