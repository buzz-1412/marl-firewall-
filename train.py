import os
import random
import numpy as np
import pandas as pd
import torch
import csv
import joblib

from model import DQN
from env_firewall import FirewallEnv
from replay_buffer import ReplayBuffer

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def main():
    set_seed(42)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_FILE = os.path.join(BASE_DIR, "data", "cic_iot_diad_step3_with_anomaly.csv")
    MODEL_OUT = os.path.join(BASE_DIR, "models", "adaptive_firewall_rl_controller.pth")
    SCALER_FILE = os.path.join(BASE_DIR, "models", "heuristic_scaler.pkl")

    os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

    # ---- TRAIN LOG ----
    LOG_FILE = os.path.join(BASE_DIR, "models", "adaptive_train_log.csv")
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "avg_loss", "epsilon", "final_load", "avg_packet_loss"])
    
    # Load scaler
    if os.path.exists(SCALER_FILE):
        scaler = joblib.load(SCALER_FILE)
        print("[INFO] Loaded heuristic scaler:", SCALER_FILE)
    else:
        print("[ERROR] Heuristic scaler NOT found. Please run fit_heuristic_scaler.py first.")
        return

    # Initialize environment
    env = FirewallEnv(DATA_FILE, window_size=1000, scaler=scaler)
    
    state_dim = 6
    action_dim = 7

    policy_net = DQN(state_dim, action_dim)
    target_net = DQN(state_dim, action_dim)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=1e-3)
    buffer = ReplayBuffer(capacity=10000) # Smaller capacity for system-level steps

    gamma = 0.99
    batch_size = 64
    target_update_steps = 100
    
    episodes = 15
    eps_start = 0.9
    eps_end = 0.05
    eps_decay = 0.95
    epsilon = eps_start

    global_step = 0

    print("[INFO] Starting adaptive RL training...")
    for ep in range(episodes):
        state = env.reset()
        ep_reward = 0.0
        losses = []
        loads = []
        losses_rate = []

        for t in range(100): # 100 steps per episode
            if np.random.rand() < epsilon:
                action = np.random.randint(action_dim)
            else:
                with torch.no_grad():
                    q = policy_net(torch.tensor(state))
                    action = int(torch.argmax(q).item())

            next_state, reward, done = env.step(action)
            if next_state is None: break

            buffer.push(state, action, reward, next_state, done)
            state = next_state
            ep_reward += reward
            global_step += 1
            
            # Log metrics from environment internal simulator
            loads.append(env.simulator.load)
            losses_rate.append(env.simulator.packet_loss_rate)

            # Optimization
            if len(buffer) >= batch_size:
                s, a, r, s2, d = buffer.sample(batch_size)
                
                s = torch.tensor(np.array(s), dtype=torch.float32)
                a = torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1)
                r = torch.tensor(np.array(r), dtype=torch.float32)
                s2 = torch.tensor(np.array(s2), dtype=torch.float32)
                d = torch.tensor(np.array(d), dtype=torch.float32)

                q_sa = policy_net(s).gather(1, a).squeeze(1)
                with torch.no_grad():
                    next_actions = torch.argmax(policy_net(s2), dim=1, keepdim=True)
                    q_next = target_net(s2).gather(1, next_actions).squeeze(1)
                    target = r + gamma * q_next * (1.0 - d)

                loss = torch.mean((q_sa - target) ** 2)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())

            if global_step % target_update_steps == 0:
                target_net.load_state_dict(policy_net.state_dict())

            if done:
                break
        if (ep + 1) % 5 == 0:
            torch.save(policy_net.state_dict(), MODEL_OUT.replace(".pth", f"_ep{ep+1}.pth"))
            torch.save(policy_net.state_dict(), MODEL_OUT)
            print(f"[INFO] Intermediate model saved at episode {ep+1}")

        epsilon = max(eps_end, epsilon * eps_decay)
        avg_loss = np.mean(losses) if losses else 0.0
        avg_load = np.mean(loads) if loads else 0.0
        avg_p_loss = np.mean(losses_rate) if losses_rate else 0.0

        print(f"[EP {ep:02d}] R={ep_reward:.1f} Load={avg_load:.1f}% P_Loss={avg_p_loss:.2%} eps={epsilon:.2f}")

        # Write to log
        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([ep, ep_reward, avg_loss, epsilon, avg_load, avg_p_loss])

    torch.save(policy_net.state_dict(), MODEL_OUT)
    print(f"[OK] Training complete. Model saved to: {MODEL_OUT}")

if __name__ == "__main__":
    main()
