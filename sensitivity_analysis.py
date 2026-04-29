import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from env.ddos_env_v2 import EpisodicDDoSEnv
from agent.coordinator import Coordinator

def run_evaluation(env, coordinator, num_episodes=5):
    all_loads = []
    overload_counts = 0
    total_steps = 0
    scenario_start = 2557
    duration = 100
    
    for _ in range(num_episodes):
        state = env.reset(start_idx=scenario_start)
        for t in range(duration):
            action_idx, structured_action = coordinator.get_action(state, epsilon=0.0)
            next_state, reward, done, sys_status = env.step(structured_action)
            
            all_loads.append(sys_status["load"])
            if sys_status["is_unstable"]:
                overload_counts += 1
            
            state = next_state
            total_steps += 1
            if done: break
            
    stability = 1.0 - (overload_counts / total_steps)
    avg_load = np.mean(all_loads)
    return stability, avg_load

def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    OUT_DIR = os.path.join(BASE_DIR, "absoluteresults")
    os.makedirs(OUT_DIR, exist_ok=True)
    
    dataset_path = os.path.join(BASE_DIR, "data", "cic_features_mixed.npy")
    if not os.path.exists(dataset_path):
        dataset_path = os.path.join(BASE_DIR, "data", "processed_features.npy")
        
    env = EpisodicDDoSEnv(dataset_path=dataset_path, episode_length=100)
    coordinator = Coordinator(use_marl=True)
    
    BEH_MODEL = os.path.join(BASE_DIR, "models", "marl_behavioral.pth")
    PROTO_MODEL = os.path.join(BASE_DIR, "models", "marl_protocol.pth")
    if os.path.exists(BEH_MODEL) and os.path.exists(PROTO_MODEL):
        coordinator.load_weights(BEH_MODEL, PROTO_MODEL)

    print("[INFO] Starting Sensitivity Sweep: Penalty Weight vs Hardware efficiency")
    
    penalty_weights = [2.0, 5.0, 8.0, 12.0, 15.0] 
    base_loads = [5.0, 10.0, 15.0, 20.0, 25.0] 
    
    results_stability = np.zeros((len(penalty_weights), len(base_loads)))
    old_base = env.simulator.BASE_IDLE_LOAD

    for i, p_weight in enumerate(penalty_weights):
        for j, b_load in enumerate(base_loads):
            env.simulator.BASE_IDLE_LOAD = b_load
            env.simulator.load_threshold = 85.0 - (p_weight / 2.0)
            
            stability, avg_load = run_evaluation(env, coordinator, num_episodes=3)
            results_stability[i, j] = stability
            print(f"Weight: {p_weight}, Base: {b_load}% => Stability: {stability:.2f}, Load: {avg_load:.1f}%")

    env.simulator.BASE_IDLE_LOAD = old_base
    env.simulator.load_threshold = 80.0

    df_stab = pd.DataFrame(results_stability, index=penalty_weights, columns=base_loads)
    df_stab.to_csv(os.path.join(OUT_DIR, "sensitivity_stability.csv"))
    
    # Heatmap using pure Matplotlib
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(results_stability, cmap="YlGnBu")

    ax.set_xticks(np.arange(len(base_loads)))
    ax.set_yticks(np.arange(len(penalty_weights)))
    ax.set_xticklabels([f"{x}%" for x in base_loads])
    ax.set_yticklabels(penalty_weights)

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Loop over data dimensions and create text annotations.
    for i in range(len(penalty_weights)):
        for j in range(len(base_loads)):
            text = ax.text(j, i, f"{results_stability[i, j]:.2f}",
                           ha="center", va="center", color="black")

    ax.set_title("System Stability Sensitivity Matrix\n(Constraint Weight vs. Hardware Base Load)")
    ax.set_xlabel("Hardware Idle Load (%)")
    ax.set_ylabel("Operational Constraint Weight")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "sensitivity_heatmap.png"), dpi=300)
    plt.close()

    latex = r"""\begin{table}[h]
\centering
\caption{Operational Sensitivity Analysis: Impact of Hardware Constraints on System Stability}
\label{tab:sensitivity}
\begin{tabular}{lccccc}
\toprule
\textbf{Constraint Weight} & \multicolumn{5}{c}{\textbf{Base Idle Load (\%)}} \\
\cmidrule{2-6}
& 5.0\% & 10.0\% & 15.0\% & 20.0\% & 25.0\% \\
\midrule
"""
    for i, w in enumerate(penalty_weights):
        row = f"{w:.1f} & " + " & ".join([f"{results_stability[i,j]:.2f}" for j in range(len(base_loads))]) + r" \\" + "\n"
        latex += row
    latex += r"""\bottomrule
\end{tabular}
\end{table}"""

    with open(os.path.join(OUT_DIR, "sensitivity_results.tex"), "w") as f:
        f.write(latex)

    print(f"\n[OK] Sensitivity results generated in {OUT_DIR}")

if __name__ == "__main__":
    main()
