import numpy as np
import os
import random
import sys

# Provide paths
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from env.simulator import Simulator
from features.feature_extractor import TemporalFeatureExtractor
from agent.coordinator import Coordinator

def fallback_determine_ground_truth(global_idx):
    if (200 <= global_idx < 300) or (500 <= global_idx < 650):
        return True
    return False

def get_effective_drop_rate(structured_action, tcp_ratio, udp_ratio):
    t_level = structured_action["throttle_level"]
    p_target = structured_action["protocol_target"]
    
    if t_level == 0: drop_rate = 0.0
    elif t_level == 1: drop_rate = 0.2
    elif t_level == 2: drop_rate = 0.5
    elif t_level == 3: drop_rate = 0.8
    elif t_level == 4: drop_rate = 0.97
        
    if p_target == 1: target_multiplier = tcp_ratio
    elif p_target == 2: target_multiplier = udp_ratio
    else: target_multiplier = 1.0
        
    return drop_rate * target_multiplier

class EpisodicDDoSEnv:
    def __init__(self, dataset_path, episode_length=60):
        self.dataset_path = dataset_path
        self.episode_length = episode_length
        self.simulator = Simulator()
        self.feature_extractor = TemporalFeatureExtractor()
        self.coordinator = Coordinator()
        
        self.dataset = None
        self._load_dataset()
        self.current_step = 0
        self.start_idx = 0
        self.state_dim = 13
        self.action_dim = 15 # 5 levels * 3 targets
        self.diag_count = 0 
        self.episode = 0

    def _load_dataset(self):
        if os.path.exists(self.dataset_path):
            self.dataset = np.load(self.dataset_path)
            print(f"[INFO] Loaded Dataset shape: {self.dataset.shape}")
        else:
            print(f"[ERROR] Dataset not found at {self.dataset_path}")
            self.dataset = np.ones((1000, 5), dtype=np.float32)

    def reset(self, start_idx=None):
        """
        Resets environment to a new random episode start or a specified index.
        """
        self.feature_extractor.reset()
        self.simulator.reset()
        
        if start_idx is not None:
            self.start_idx = start_idx
        else:
            self.start_idx = random.randint(0, len(self.dataset) - self.episode_length)
            
        self.current_step = 0
        base_features = self.dataset[self.start_idx]
        state = self.feature_extractor.get_temporal_state(base_features, self.simulator.load)
        return state

    def step(self, structured_action):
        idx = self.start_idx + self.current_step
        if idx >= len(self.dataset):
            idx = len(self.dataset) - 1
            
        base_features = self.dataset[idx]
        
        sys_status = self.simulator.apply_dynamics(base_features, structured_action)
        
        self.current_step += 1
        done = self.current_step >= self.episode_length
        
        next_base_features = self.dataset[self.start_idx + self.current_step] if not done else base_features
        next_state = self.feature_extractor.get_temporal_state(next_base_features, sys_status["load"])
        
        # --- NEW HARDENED REWARD FUNCTION ---
        load = sys_status["load"]
        global_idx = self.start_idx + self.current_step - 1
        
        # Ground-Truth extractor
        if len(base_features) >= 6:
            attack_ratio = base_features[5]
            is_attack = (attack_ratio > 0.05) 
        else:
            is_attack = fallback_determine_ground_truth(global_idx)
        
        tcp_ratio, udp_ratio = base_features[3], base_features[4]
        t_level = structured_action["throttle_level"]
        p_target = structured_action["protocol_target"]
        
        # 1. Calculate drop rate and effective goodput for this step
        drop_rate = get_effective_drop_rate(structured_action, tcp_ratio, udp_ratio)
        step_goodput = 1.0 - drop_rate if not is_attack else 1.0 # Only meaningful during benign/mixed
        
        reward = 0.0
        
        if not is_attack:
            # BENIGN CASE: Prioritize absolute preservation
            if t_level == 0:
                reward += 10.0 # Reward for inactivity during benign
            else:
                # HEAVY FP PENALTY: -25.0 flat to discourage "blind throttling"
                reward -= 25.0
                reward -= (t_level * 5.0) # Additional scaling penalty
        else:
            # ATTACK CASE: Prioritize stability AND precision
            
            # A. Stability Bonus (Scale by load reduction)
            if load < 80.0:
                reward += 20.0
            
            # B. Surgical Precision Checklist
            is_dominant_udp = (udp_ratio > 0.6)
            is_dominant_tcp = (tcp_ratio > 0.6)
            
            # Strong surgical bonus ONLY if criteria met
            matches_target = (is_dominant_udp and p_target == 2) or (is_dominant_tcp and p_target == 1)
            high_intensity = (t_level >= 2)
            healthy_goodput = (step_goodput > 0.8) # Keep benign flow alive
            
            if matches_target and high_intensity and healthy_goodput:
                # ITERATION 2: Escalated bonus for forceful hit
                reward += 150.0 
            
            # C. Inaction Penalty during Peak
            if load > 60.0 and t_level == 0:
                # ITERATION 2: Increased inaction severity
                reward -= 60.0
                
            # D. Base Mitigation Reward (Scaled by drop rate)
            reward += (drop_rate * 50.0)

        # 3. ITERATION 2: SQUARED OVERLOAD PENALTY (-100.0 base + squared severity)
        if load > 80.0:
            # Squared scaling: 100% load results in -100 + (20**2) = -500.0
            severity_sq = (load - 80.0) ** 2
            reward -= (100.0 + severity_sq)
            
        return next_state, reward, done, sys_status
