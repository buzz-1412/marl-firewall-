import numpy as np

class SystemSimulator:
    def __init__(self):
        self.load = 20.0 # 0-100%
        self.queue_size = 0.0 # 0-1000 packets
        self.latency = 5.0 # ms
        self.packet_loss_rate = 0.01 # 1% baseline loss
        
        # Action mappings:
        # 0: Do nothing
        # 1: Increase drop rate (low)
        # 2: Increase drop rate (high)
        # 3: Aggressive filtering
        # 4: Throttle TCP
        # 5: Throttle UDP
        # 6: Throttle HTTP

    def reset(self):
        self.load = 20.0
        self.queue_size = 0.0
        self.latency = 5.0
        self.packet_loss_rate = 0.01
        return self._get_stats()

    def _get_stats(self):
        return {
            "load": self.load,
            "queue_size": self.queue_size,
            "latency": self.latency,
            "packet_loss_rate": self.packet_loss_rate
        }

    def apply_action(self, action, traffic_intensity, attack_intensity):
        """
        traffic_intensity: total incoming packets/s
        attack_intensity: fraction of traffic that is malicious (0-1)
        """
        # 1. Base dynamics (traffic increases load)
        incoming_load = (traffic_intensity / 10000.0) * 100.0  # Normalized to 100% at 10k flows
        self.load = 0.8 * self.load + 0.2 * incoming_load
        
        # 2. Action effects
        action_packet_drop = 0.0
        action_throttling_penalty = 0.0
        
        if action == 0: pass
        elif action == 1:
            action_packet_drop = 0.1 # 10% additional drop across the board
            self.load -= 5.0
        elif action == 2:
            action_packet_drop = 0.3 # 30% additional drop
            self.load -= 15.0
        elif action == 3:
            # Aggressive filtering (uses more CPU but reduces load by dropping more malicious packets)
            action_packet_drop = 0.2 * attack_intensity # Targeted drop
            self.load += 5.0 # Overhead
            self.load -= 10.0 * attack_intensity
        elif action >= 4:
            # Throttling
            action_packet_drop = 0.05
            self.load -= 3.0
            action_throttling_penalty = 0.05

        # 3. Queue and Latency dynamics
        if self.load > 80.0:
            self.queue_size += (self.load - 80.0) * 5.0
        else:
            self.queue_size *= 0.9
            
        self.queue_size = max(0.0, min(1000.0, self.queue_size))
        self.latency = 5.0 + (self.queue_size / 100.0) * 10.0 # Base 5ms + queue delay
        
        # Calculate actual packet loss
        # Base loss + overflow loss + action-driven loss
        overflow_loss = max(0.0, (self.queue_size - 900.0) / 100.0) * 0.5
        self.packet_loss_rate = 0.01 + overflow_loss + action_packet_drop
        
        # Update metrics for rewards
        # leg_loss = packet_loss_rate * (1 - attack_intensity)
        # over_throttling = action_throttling_penalty

        return self._get_stats()
