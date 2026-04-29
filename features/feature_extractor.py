import numpy as np
import os
import sys

# Ensure utils is accessible
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'utils'))
from buffers import RollingBuffer

class TemporalFeatureExtractor:
    def __init__(self):
        self.prev_pps = 0.0
        self.prev_entropy = 0.0
        self.short_term_buffer = RollingBuffer(size=5)
        self.long_term_buffer = RollingBuffer(size=30)
        
    def reset(self):
        self.prev_pps = 0.0
        self.prev_entropy = 0.0
        self.short_term_buffer.reset()
        self.long_term_buffer.reset()
        
    def get_temporal_state(self, base_features, load):
        """
        base_features: [pps, bps, unique_ips (entropy), tcp_ratio, udp_ratio]
        load: Current system load
        Returns ~11D state vector: base (5) + load (1) + temporal (4) = 10 (or keep adding)
        Actually base_features has shape (5,).
        temporal: delta_pps, delta_entropy, short_term_avg (PPS), long_term_avg (PPS).
        """
        pps = base_features[0]
        entropy = base_features[2]
        
        delta_pps = pps - self.prev_pps
        delta_entropy = entropy - self.prev_entropy
        
        self.short_term_buffer.append(pps)
        self.long_term_buffer.append(pps)
        
        short_avg = self.short_term_buffer.get_avg()
        long_avg = self.long_term_buffer.get_avg()
        
        self.prev_pps = pps
        self.prev_entropy = entropy
        
        urgency_score = min(1.0, max(0.0, (load - 60.0) / 30.0))
        
        # New: Protocol Shift Intensity (Detection of sudden traffic mix changes)
        tcp_ratio, udp_ratio = base_features[3], base_features[4]
        if not hasattr(self, 'prev_tcp_ratio'):
            self.prev_tcp_ratio, self.prev_udp_ratio = tcp_ratio, udp_ratio
            
        proto_shift = abs(tcp_ratio - self.prev_tcp_ratio) + abs(udp_ratio - self.prev_udp_ratio)
        self.prev_tcp_ratio, self.prev_udp_ratio = tcp_ratio, udp_ratio
        
        # New: Protocol Dominance (Helps distinguish surgical targeting windows)
        proto_dominance = abs(tcp_ratio - udp_ratio)
        
        state = np.zeros(13, dtype=np.float32)
        state[0:5] = base_features[:5]
        state[5] = load
        state[6] = delta_pps
        state[7] = delta_entropy
        state[8] = short_avg
        state[9] = long_avg
        state[10] = urgency_score
        state[11] = proto_shift
        state[12] = proto_dominance
        
        return state
