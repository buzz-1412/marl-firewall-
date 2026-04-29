import os
import pandas as pd
import matplotlib.pyplot as plt
import re
import numpy as np

def generate_report_package():
    # Script is inside 2agentmarlresults/ folder. Data is in the parent project root.
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    LOG_FILE = os.path.join(BASE_DIR, "models", "marl_joint_log.csv")
    EVAL_FILE = os.path.join(BASE_DIR, "marl_results", "advanced_evaluation_summary.txt")
    REPORT_DIR = os.path.dirname(os.path.abspath(__file__))
    
    os.makedirs(REPORT_DIR, exist_ok=True)
    
    # 1. GENERATE CONVERGENCE PLOT
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        color = 'tab:blue'
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Shared Reward (Mitigation + Stability)', color=color)
        # Smoothing for better visualization
        df['smoothed_reward'] = df['reward'].rolling(window=20).mean()
        ax1.plot(df['episode'], df['smoothed_reward'], color=color, alpha=0.9, linewidth=2, label='Smoothed Reward')
        ax1.scatter(df['episode'], df['reward'], color=color, alpha=0.1, s=10)
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        ax2 = ax1.twinx()
        color = 'tab:red'
        ax2.set_ylabel('Epsilon (Exploration Rate)', color=color)
        ax2.plot(df['episode'], df['eps'], color=color, linestyle='--', alpha=0.7, label='Epsilon')
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.set_ylim(0, 1.1)
        
        plt.title('MARL Convergence Breakdown: Behavioral + Protocol Specialization', fontsize=14)
        fig.tight_layout()
        plt.savefig(os.path.join(REPORT_DIR, "convergence_breakdown.png"), dpi=200)
        plt.close()
        print("[OK] Generated convergence_breakdown.png")
    
    # 2. PARSE EVALUATION DATA
    scenarios = ["BENIGN", "ATTACK PEAK", "BALANCED SHIFT"]
    rl_data = {} # {Scenario: [Load, Overloads, Goodput, Mitigation, Selectivity, RespStr, F1]}
    
    if os.path.exists(EVAL_FILE):
        content = open(EVAL_FILE).read()
        for scenario in scenarios:
            # Find the section for the scenario
            pattern = rf"\[{scenario}\].*?RL Agent \(L3\)\s+\|\s+([\d\.]+).*?\|\s+([\d\.]+).*?\|\s+([\d\.]+).*?\|\s+([\d\.]+).*?\|\s+([\d\.]+).*?\|\s+([\d\.]+).*?\|\s+([\d\.]+)"
            match = re.search(pattern, content, re.DOTALL)
            if match:
                rl_data[scenario] = [float(x) for x in match.groups()]
                
    # 3. GENERATE BENCHMARK BARS
    if rl_data:
        labels = list(rl_data.keys())
        # Mitigation is index 3
        mitigation_vals = [rl_data[s][3] for s in labels]
        # Goodput is index 2
        goodput_vals = [rl_data[s][2] for s in labels]
        
        x = np.arange(len(labels))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        rects1 = ax.bar(x - width/2, mitigation_vals, width, label='Mitigation (%)', color='#2ecc71', alpha=0.8)
        rects2 = ax.bar(x + width/2, goodput_vals, width, label='Goodput (%)', color='#3498db', alpha=0.8)
        
        ax.set_ylabel('Efficiency Score (%)')
        ax.set_title('MARL Cross-Scenario Performance: Surgical Efficacy', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 105)
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add values on top
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height:.1f}%',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), # 3 points vertical offset
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        autolabel(rects1)
        autolabel(rects2)
        
        plt.tight_layout()
        plt.savefig(os.path.join(REPORT_DIR, "surgical_benchmarks.png"), dpi=200)
        plt.close()
        print("[OK] Generated surgical_benchmarks.png")

    # 4. GENERATE SUMMARY METRICS
    summary_path = os.path.join(REPORT_DIR, "final_metrics_summary.txt")
    with open(summary_path, "w") as f:
        f.write("MARL FINAL PERFORMANCE MATRIX\n")
        f.write("="*40 + "\n")
        for sc, vals in rl_data.items():
            f.write(f"[{sc}]\n")
            f.write(f"  Mitigation:  {vals[3]:.2f}%\n")
            f.write(f"  Goodput:     {vals[2]:.2f}%\n")
            f.write(f"  Overloads:   {vals[1]:.1f}\n")
            f.write(f"  Selectivity: {vals[4]:.2f}\n")
            f.write(f"  Respond Str: {vals[5]:.2f}\n")
            f.write("-" * 20 + "\n")
    print(f"[OK] Summary written to {summary_path}")

if __name__ == "__main__":
    generate_report_package()
