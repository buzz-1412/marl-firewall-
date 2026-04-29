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

def train_marl():
    dataset_path = os.path.join(BASE_DIR, "data", "cic_features_mixed.npy")
    env = EpisodicDDoSEnv(dataset_path=dataset_path, episode_length=60)
    
    # Initialize Coordinator in MARL mode
    coordinator = Coordinator(use_marl=True)
    
    # --- ITERATION 3 CONFIG: Sledgehammer Throttling ---
    coordinator.agent_beh.optimizer = torch.optim.Adam(coordinator.agent_beh.policy_net.parameters(), lr=5e-4)
    coordinator.agent_proto.optimizer = torch.optim.Adam(coordinator.agent_proto.policy_net.parameters(), lr=1e-4)

    # Independent buffers 
    buffer_beh = ReplayBuffer(capacity=50000) 
    buffer_proto = ReplayBuffer(capacity=50000)
    
    # Hyperparameters
    episodes = 3000
    batch_size = 128 # Increased for 15-dim action space
    gamma = 0.99
    epsilon = 1.0
    eps_decay = 0.9985 
    eps_min_final = 0.05
    
    os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
    LOG_PATH = os.path.join(BASE_DIR, "models", "marl_joint_log.csv")
    log_file = open(LOG_PATH, "w", newline='')
    log_writer = csv.writer(log_file)
    log_writer.writerow(["episode", "reward", "eps"])

    print(f"[ITERATION 3] Starting Sledgehammer Throttling Training (L0-L4)...")
    
    for ep in range(episodes):
        # --- PRIORITY SAMPLING (80% Peak Attack) ---
        is_priority_peak = (random.random() < 0.80)
        start_idx = 2557 if is_priority_peak else random.randint(0, len(env.dataset) - env.episode_length)
            
        state = env.reset(start_idx=start_idx)
        ep_reward = 0.0
        
        while True:
            obs_beh = coordinator.agent_beh.get_local_state(state)
            obs_proto = coordinator.agent_proto.get_local_state(state)
            
            act_beh = coordinator.agent_beh.select_action(obs_beh, epsilon)
            act_proto = coordinator.agent_proto.select_action(obs_proto, epsilon)
            
            # Curriculum: Phase 1 (EP 0-1000) Force ALL target
            if ep < 1000:
                act_proto = 0
            
            final_level = act_beh
            final_target = act_proto
            
            # Benign safety override (pps < 5050)
            if state[0] < 5050 and state[5] < 25.0:
                final_level = 0
                final_target = 0
            
            # Confidence Capping (With Urgency Override for L4)
            is_urgent_load = (state[5] > 60.0)
            if final_target == 0 and final_level > 1 and not is_urgent_load:
                final_level = 1
            
            # Force Level 4 during urgent peaks if proposed high
            if is_urgent_load and final_level >= 2:
                final_level = max(final_level, 4) if random.random() < 0.3 else final_level

            structured_action = {"throttle_level": final_level, "protocol_target": final_target}
            
            next_state, reward, done, sys_status = env.step(structured_action)
            ep_reward += reward
            
            next_obs_beh = coordinator.agent_beh.get_local_state(next_state)
            next_obs_proto = coordinator.agent_proto.get_local_state(next_state)
            
            buffer_beh.push(obs_beh, act_beh, reward, next_obs_beh, done)
            buffer_proto.push(obs_proto, act_proto, reward, next_obs_proto, done)
            
            optimize_agent(coordinator.agent_beh, buffer_beh, batch_size, gamma)
            optimize_agent(coordinator.agent_proto, buffer_proto, batch_size, gamma)
            
            state = next_state
            if done: break
            
        if ep % 10 == 0:
            coordinator.agent_beh.update_target_network()
            coordinator.agent_proto.update_target_network()
            
        current_eps_min = 0.10 if ep < 1000 else eps_min_final
        epsilon = max(current_eps_min, epsilon * eps_decay)
        
        if ep % 100 == 0:
            phase = "STABILITY (L4-Sledge)" if ep < 1000 else "SURGICAL (L4-Expert)"
            print(f"[EP {ep:04d}][{phase}] Reward: {ep_reward:8.2f} | Eps: {epsilon:.2f} | Peak: {is_priority_peak}")
        
        # Log to CSV
        log_writer.writerow([ep, ep_reward, epsilon])
        if ep % 50 == 0:
            log_file.flush()

    # Save models
    BEH_MODEL = os.path.join(BASE_DIR, "models", "marl_behavioral.pth")
    PROTO_MODEL = os.path.join(BASE_DIR, "models", "marl_protocol.pth")
    torch.save(coordinator.agent_beh.policy_net.state_dict(), BEH_MODEL)
    torch.save(coordinator.agent_proto.policy_net.state_dict(), PROTO_MODEL)
    log_file.close()
    print(f"\n[OK] Rescue training finished. Models saved and logs written.")

def optimize_agent(agent, buffer, batch_size, gamma):
    if len(buffer) < batch_size: return
    
    s, a, r, s2, d = buffer.sample(batch_size)
    
    s = torch.tensor(np.array(s), dtype=torch.float32)
    a = torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1)
    r = torch.tensor(np.array(r), dtype=torch.float32)
    s2 = torch.tensor(np.array(s2), dtype=torch.float32)
    d = torch.tensor(np.array(d), dtype=torch.float32)
    
    q_values = agent.policy_net(s).gather(1, a).squeeze(1)
    with torch.no_grad():
        next_q = agent.target_net(s2).max(1)[0]
        target_q = r + gamma * next_q * (1.0 - d)
        
    loss = torch.mean((q_values - target_q)**2)
    agent.optimizer.zero_grad()
    loss.backward()
    agent.optimizer.step()

if __name__ == "__main__":
    train_marl()
