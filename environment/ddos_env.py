import gym
from gym import spaces
import numpy as np

from data_loader.pcap_reader import PCAPReader, MockPCAPReader
from feature_extractor.flow_features import WindowFeatureExtractor, MockWindowExtractor
from simulation.traffic_simulator import TrafficSimulator

class DDoSMitigationEnv(gym.Env):
    """
    RL Environment for DDoS Traffic Control.
    State: [pps, bps, unique_ips, tcp_ratio, udp_ratio, current_load]
    Actions: [0: No Action, 1: Level 1 RL, 2: Level 2 RL, 3: Protocol Throttling]
    """
    def __init__(self, pcap_dir=None, use_mock=True):
        super(DDoSMitigationEnv, self).__init__()
        
        self.use_mock = use_mock
        if use_mock:
            self.reader = MockPCAPReader()
            self.extractor = MockWindowExtractor()
        else:
            self.reader = PCAPReader(pcap_dir)
            self.extractor = WindowFeatureExtractor()
            
        self.simulator = TrafficSimulator()
        
        # State: 5 traffic features + 1 system load feature
        self.observation_space = spaces.Box(low=0, high=1e9, shape=(6,), dtype=np.float32)
        
        # Action: 4 discrete levels of mitigation
        self.action_space = spaces.Discrete(4)
        
        self.packet_iterator = None
        self.current_state = None
        
    def reset(self, continue_stream=False):
        self.simulator.reset()
        self.extractor.reset()
        
        # If not continuing, or if we don't have an iterator yet, create a new one
        if not self.use_mock:
            if not continue_stream or self.packet_iterator is None:
                self.packet_iterator = self.reader.stream_packets()
            
            # Get first window
            real_state = self._get_next_real_state()
            if real_state is not None:
                self.current_state = np.append(real_state, self.simulator.load)
            else:
                self.current_state = None
        else:
            # Generate initial mock state (benign)
            traffic_features = self.extractor.generate_mock_state(is_attack=False)
            self.current_state = np.append(traffic_features, self.simulator.load)
            
        return self.current_state

    def step(self, action):
        """
        1. Apply action to simulator.
        2. Get reward.
        3. Get next state.
        """
        if self.current_state is None:
            return None, 0.0, True, self.simulator._get_status()

        # 1. Simulator dynamics (Assuming current state load)
        pps_in = self.current_state[0]
        
        # In mock mode, we simulate attacks periodically.
        # In real mode, we use a PPS threshold as a heuristic.
        if self.use_mock:
            import time
            # Simple periodic attack every 20 steps
            is_attack = (time.time() * 10) % 20 < 5 
        else:
            # Heuristic: if PPS is significantly higher than baseline
            # Based on TrafficSimulator capacity_pps=10000, 5000 is 50% load.
            is_attack = pps_in > 5000

        sys_status = self.simulator.apply_dynamics(pps_in, action, is_attack)
        
        # 2. Reward function
        # Reward stability, penalize overblocking and overload
        load = sys_status["load"]
        latency = sys_status["latency"]
        
        reward = 0.0
        if load < 80.0: reward += 10.0 # Reward for stability
        if load > 90.0: reward -= 50.0 # Heavy penalty for overload
        
        # Overblocking penalty: if load is low but action is aggressive
        if load < 50.0 and action >= 2: reward -= 20.0
        
        # 3. Next state
        if self.use_mock:
            traffic_features = self.extractor.generate_mock_state(is_attack=is_attack)
            next_state = np.append(traffic_features, load)
        else:
            next_state = self._get_next_real_state()
            if next_state is not None:
                next_state = np.append(next_state, load)
        
        done = (next_state is None)
        self.current_state = next_state
        
        return self.current_state, reward, done, sys_status

    def _get_next_real_state(self):
        """
        Iterates through packets until the next window is complete.
        """
        try:
            for ts, pkt in self.packet_iterator:
                features = self.extractor.process_packet(ts, pkt)
                if features is not None:
                    return features
        except StopIteration:
            return None
        return None
