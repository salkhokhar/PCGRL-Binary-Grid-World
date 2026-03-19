import matplotlib.pyplot as plt
import os

def plot_rewards(results_dict: dict, save_dir: str):
    """Plot episode rewards for multiple models over time."""
    plt.figure(figsize=(10, 5))
    for label, rewards in results_dict.items():
        plt.plot(rewards, label=f"Reward ({label})", alpha=0.7)
    
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Evaluation Rewards Comparison")
    plt.legend()
    plt.grid(True)
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "evaluation_rewards.png"))
    plt.close()

def plot_success_summary(success_rates: dict, save_dir: str):
    """Plot success rates for multiple models as a side-by-side bar chart."""
    plt.figure(figsize=(8, 6))
    labels = list(success_rates.keys())
    rates = list(success_rates.values())
    
    plt.bar(labels, rates, color=['lightblue', 'lightgreen', 'orange', 'red'][:len(labels)])
    plt.ylim(0, 100)
    plt.ylabel("Percentage (%)")
    plt.title("Success Rate Comparison")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add value labels on top of bars
    for i, rate in enumerate(rates):
        plt.text(i, rate + 1, f"{rate:.1f}%", ha='center', fontweight='bold')
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "success_rate.png"))
    plt.close()
