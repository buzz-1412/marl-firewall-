import os
import torch
import numpy as np
import random
from collections import deque

from model import DQN
from replay_buffer import ReplayBuffer
from environment.ddos_env import DDoSMitigationEnv

def train():
    # 1. Setup Environment
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    pcap_dir = os.path.join(BASE_DIR, "data", "nd")
    
    # Switch to use_mock=False since data is now available
    env = DDoSMitigationEnv(pcap_dir=pcap_dir, use_mock=False)
    state_dim = 6
    action_dim = 4

    # 2. Setup Agent
    policy_net = DQN(state_dim, action_dim)
    target_net = DQN(state_dim, action_dim)
    target_net.load_state_dict(policy_net.state_dict())
    
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=1e-3)
    buffer = ReplayBuffer(capacity=10000)
    
    # 3. Parameters
    episodes = 20
    steps_per_episode = 200 # Increased to cover more traffic
    batch_size = 64
    gamma = 0.99
    epsilon = 0.9
    eps_decay = 0.995
    eps_min = 0.05
    
    # 3.1 Setup Logging
    os.makedirs("models", exist_ok=True)
    LOG_FILE = "models/ddos_train_log.csv"
    import csv
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "avg_load", "avg_latency", "epsilon"])

    print(f"[INFO] Starting DDoS Control Training (REAL PCAP Mode)...")
    
    for ep in range(episodes):
        # Use continue_stream=True to keep moving through the PCAP files
        state = env.reset(continue_stream=(ep > 0))
        if state is None:
            print(f"[WARN] No more data found at start of Episode {ep}. Stopping.")
            break
            
        ep_reward = 0.0
        loads = []
        latencies = []
        
        for t in range(steps_per_episode):
            # Epsilon-greedy selection
            if random.random() < epsilon:
                action = random.randint(0, action_dim - 1)
            else:
                with torch.no_grad():
                    state_t = torch.tensor(state, dtype=torch.float32)
                    action = int(torch.argmax(policy_net(state_t)).item())
            
            # 4. Step through env
            next_state, reward, done, sys_status = env.step(action)
            ep_reward += reward
            loads.append(sys_status["load"])
            latencies.append(sys_status["latency"])
            
            # Store in buffer
            if next_state is not None:
                buffer.push(state, action, reward, next_state, done)
                state = next_state
            
            # 5. Learn from replay buffer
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
                
            if done: break
            
        # Target network update
        if ep % 5 == 0:
            target_net.load_state_dict(policy_net.state_dict())
            
        epsilon = max(eps_min, epsilon * eps_decay)
        avg_load = np.mean(loads) if loads else 0.0
        avg_latency = np.mean(latencies) if latencies else 0.0
        
        print(f"[EP {ep:02d}] Reward: {ep_reward:.2f} | Load: {avg_load:.1f}% | Latency: {avg_latency:.1f}ms")
        
        # Log metrics
        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([ep, ep_reward, avg_load, avg_latency, epsilon])
            
    # Save the model
    torch.save(policy_net.state_dict(), "models/ddos_control_model.pth")
    print(f"[OK] Training finished. Model saved. Log: {LOG_FILE}")

if __name__ == "__main__":
    train()
