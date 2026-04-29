import os
import sys
import torch
import numpy as np
import random
import csv

# Setup paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from env.ddos_env_v2 import EpisodicDDoSEnv
from agent.coordinator import Coordinator
from utils.replay import ReplayBuffer

def train():
    dataset_path = os.path.join(BASE_DIR, "data", "cic_features_mixed.npy")
    if not os.path.exists(dataset_path):
        dataset_path = os.path.join(BASE_DIR, "data", "processed_features.npy")
    
    env = EpisodicDDoSEnv(dataset_path=dataset_path, episode_length=60)
    
    coordinator = Coordinator(state_dim=env.state_dim)
    buffer = ReplayBuffer(capacity=10000)
    
    # Extract DQN references from Coordinator
    policy_net = coordinator.decision_module.policy_net
    target_net = coordinator.decision_module.target_net
    optimizer = coordinator.decision_module.optimizer
    
    episodes = 5000
    batch_size = 64
    gamma = 0.99
    epsilon = 1.0 # Reset for 5k run
    eps_decay = 0.9995 # Ultra-slow decay for 5k eps
    eps_min = 0.05
    eval_consecutive_count = 0 
    
    # Identify attack/benign pools for Fix 4b
    dataset = env.dataset
    attack_indices = [i for i in range(len(dataset) - env.episode_length) if dataset[i, 5] > 0.3]
    benign_indices = [i for i in range(len(dataset) - env.episode_length) if dataset[i, 5] < 0.05]
    
    os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
    LOG_FILE = os.path.join(BASE_DIR, "models", "marl_train_log.csv")
    
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "avg_load", "avg_latency", "epsilon"])
        
    print(f"[INFO] Starting 5000-episode Hyper-Precision Training...")
    
    for ep in range(episodes):
        # Fix 4b: 65% attack, 35% benign
        if random.random() < 0.65 and attack_indices:
            start_idx = random.choice(attack_indices)
        elif benign_indices:
            start_idx = random.choice(benign_indices)
        else:
            start_idx = random.randint(0, len(dataset) - env.episode_length)
            
        state = env.reset(start_idx=start_idx)
        env.episode = ep # Track for diagnostics
        ep_reward = 0.0
        loads = []
        latencies = []
        mitigations = []
        is_attack_episode = (env.dataset[start_idx, 5] > 0.1)
        
        while True:
            # Emulates MARL Coordinator passing state to the respective agents
            action_idx, structured_action = coordinator.get_action(state, epsilon)
            
            # Step environment
            next_state, reward, done, sys_status = env.step(structured_action)
            ep_reward += reward
            loads.append(sys_status["load"])
            latencies.append(sys_status["latency"])
            
            # Extract ratios for priority weighting
            tcp_ratio, udp_ratio = env.dataset[env.start_idx + env.current_step - 1, 3:5]
            p_target = structured_action["protocol_target"]
            is_precise = (udp_ratio > 0.55 and p_target == 2) or (tcp_ratio > 0.55 and p_target == 1)
            is_attack_window = (env.dataset[env.start_idx + env.current_step - 1, 5] > 0.05)
            
            # Replay Buffer
            buffer.push(state, action_idx, reward, next_state, done)
            
            # Fix: 5x sampling weight for High-Value Precise Intensity states
            if is_attack_window and is_precise and structured_action["throttle_level"] >= 2:
                for _ in range(4): 
                    buffer.push(state, action_idx, reward, next_state, done)
                
            state = next_state
            
            # Learn
            if len(buffer) > batch_size:
                s_batch, a_batch, r_batch, s2_batch, d_batch = buffer.sample(batch_size)
                
                s_batch = torch.tensor(np.array(s_batch), dtype=torch.float32)
                a_batch = torch.tensor(np.array(a_batch), dtype=torch.int64).unsqueeze(1)
                r_batch = torch.tensor(np.array(r_batch), dtype=torch.float32)
                s2_batch = torch.tensor(np.array(s2_batch), dtype=torch.float32)
                d_batch = torch.tensor(np.array(d_batch), dtype=torch.float32)
                
                q_values = policy_net(s_batch).gather(1, a_batch).squeeze(1)
                with torch.no_grad():
                    next_q = target_net(s2_batch).max(1)[0]
                    target_q = r_batch + gamma * next_q * (1.0 - d_batch)
                    
                loss = torch.mean((q_values - target_q)**2)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
            if done:
                break
                
        # [EVALUATION LOOP] Fix 4d
        if ep > 0 and ep % 100 == 0:
            eval_mitigations = []
            eval_goodputs = []
            print(f"\n[EVAL] Starting 25 episodes at EP {ep}...")
            for _ in range(25):
                # Pick a random attack index for eval
                e_start = random.choice(attack_indices) if attack_indices else 0
                e_state = env.reset(start_idx=e_start)
                e_ep_mit = []
                e_ep_gdp = []
                while True:
                    e_idx, e_struct = coordinator.get_action(e_state, epsilon=0.0) # Greedy
                    e_s2, e_rew, e_done, e_st = env.step(e_struct)
                    # Simple mitigation calc for logging
                    if e_st["load"] > 0:
                        e_ep_mit.append(e_rew / 100.0) # Proxy
                    e_ep_gdp.append(1.0 if not (e_st["load"] > 80) else 0.5) 
                    e_state = e_s2
                    if e_done: break
                eval_mitigations.append(np.mean(e_ep_mit))
            
            curr_eval_mit = np.mean(eval_mitigations) * 100
            print(f"[EVAL] ep={ep} mitigation={curr_eval_mit:.1f}%")
            
            # Fix 4e: Early stopping
            if curr_eval_mit >= 50.0:
                eval_consecutive_count += 1
                if eval_consecutive_count >= 2:
                    print(f"[STOP] Target reached: {curr_eval_mit:.1f}%")
                    break
            else:
                eval_consecutive_count = 0

    # Save model
    MODEL_FILE = os.path.join(BASE_DIR, "models", "marl_ddos_model.pth")
    torch.save(policy_net.state_dict(), MODEL_FILE)
    print(f"\n[OK] Training finished. Model saved to {MODEL_FILE}")

if __name__ == "__main__":
    train()
