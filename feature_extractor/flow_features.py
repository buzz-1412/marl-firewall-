import dpkt
import numpy as np
from collections import defaultdict

class WindowFeatureExtractor:
    """
    Groups packets into fixed-time windows and extracts system state features.
    """
    def __init__(self, window_duration=1.0):
        self.window_duration = float(window_duration)
        self.current_window_start = None
        
        # Current window stats
        self.pkt_count = 0
        self.byte_sum = 0
        self.src_ips = set()
        self.tcp_count = 0
        self.udp_count = 0
        
    def reset(self):
        """
        Clears all window statistics and resets the timestamp.
        """
        self.current_window_start = None
        self.pkt_count = 0
        self.byte_sum = 0
        self.src_ips = set()
        self.tcp_count = 0
        self.udp_count = 0

    def process_packet(self, ts, pkt):
        """
        Processes a single packet. If the window duration has passed, returns
        the feature vector and resets the window.
        """
        if self.current_window_start is None:
            self.current_window_start = ts
            
        # If the window is complete, return features and reset
        if ts > self.current_window_start + self.window_duration:
            features = self._calculate_features()
            self._reset_window(ts)
            return features
            
        # Accumulate stats
        try:
            # CAIDA traces often use DLT_RAW (no ethernet header).
            # The first byte 0x45 indicates an IPv4 packet (Version 4, Header Length 5).
            if pkt[0] == 0x45:
                ip = dpkt.ip.IP(pkt)
            else:
                # Fallback to Ethernet
                eth = dpkt.ethernet.Ethernet(pkt)
                ip = eth.data
            
            if not isinstance(ip, dpkt.ip.IP):
                return None
            
            self.pkt_count += 1
            self.byte_sum += len(pkt)
            self.src_ips.add(ip.src)
            
            if isinstance(ip.data, dpkt.tcp.TCP):
                self.tcp_count += 1
            elif isinstance(ip.data, dpkt.udp.UDP):
                self.udp_count += 1
                
        except Exception:
            # Skip malformed packets
            pass
            
        return None

    def _calculate_features(self):
        """
        Computes the final feature vector for the window.
        """
        if self.pkt_count == 0:
            return np.zeros(5, dtype=np.float32)
            
        pps = self.pkt_count / self.window_duration
        bps = self.byte_sum / self.window_duration
        unique_ips = len(self.src_ips) / self.pkt_count # Ratio of unique sources
        tcp_ratio = self.tcp_count / self.pkt_count
        udp_ratio = self.udp_count / self.pkt_count
        
        return np.array([pps, bps, unique_ips, tcp_ratio, udp_ratio], dtype=np.float32)

    def _reset_window(self, next_ts):
        self.current_window_start = next_ts
        self.pkt_count = 0
        self.byte_sum = 0
        self.src_ips = set()
        self.tcp_count = 0
        self.udp_count = 0

class MockWindowExtractor:
    """
    Synthetic feature generator to simulate DDoS attack scenarios without PCAPs.
    """
    def __init__(self, window_duration=1.0):
        self.tick = 0
        
    def generate_mock_state(self, is_attack=False):
        """
        Generates a state vector representing either benign or attack traffic.
        """
        if is_attack:
            # High PPS, High BPS, High unique IPs (randomized sources), High UDP
            pps = np.random.uniform(5000, 10000)
            bps = np.random.uniform(1e6, 5e6)
            unique_ips = np.random.uniform(0.5, 0.9)
            tcp_ratio = np.random.uniform(0.1, 0.2)
            udp_ratio = np.random.uniform(0.8, 0.9)
        else:
            # Low PPS, Low BPS, Low unique IPs, Balanced ratios
            pps = np.random.uniform(100, 500)
            bps = np.random.uniform(1e4, 5e4)
            unique_ips = np.random.uniform(0.01, 0.1)
            tcp_ratio = np.random.uniform(0.4, 0.6)
            udp_ratio = np.random.uniform(0.1, 0.3)
            
        return np.array([pps, bps, unique_ips, tcp_ratio, udp_ratio], dtype=np.float32)
