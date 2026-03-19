import os
import argparse
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from env.binary_env import BinaryPCGRLEnv
from models.network import CustomCNN
from evaluation.metrics import evaluate_grid, get_success_rate, get_change_percentage
from evaluation.plots import plot_rewards, plot_success_summary

def evaluate_model(model_path: str, n_episodes: int, representation: str):
    """Evaluate a single model and return results."""
    if not model_path.endswith(".zip"):
        model_path += ".zip"
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Skipping.")
        return None

    print(f"\nEvaluating {representation} model: {os.path.basename(model_path)}...")
    model = PPO.load(model_path)
    env = BinaryPCGRLEnv(representation_type=representation)
    
    rewards = []
    successes = []
    
    for i in range(n_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            
        grid_metrics = evaluate_grid(env.grid)
        rewards.append(episode_reward)
        successes.append(grid_metrics["is_connected"])
        
    return {
        "rewards": rewards,
        "success_rate": get_success_rate(successes),
        "avg_reward": np.mean(rewards)
    }

def run_comparison(model_paths: list = None, n_episodes: int = 100):
    """Run evaluation for specified models and plot comparison."""
    if model_paths is None or len(model_paths) == 0:
        models_to_evaluate = [
            ("models/ppo_binary_narrow_final", "narrow"),
            ("models/ppo_binary_wide_final", "wide")
        ]
    else:
        models_to_evaluate = []
        for path in model_paths:
            # Auto-detect representation from filename
            rep = "narrow" if "narrow" in path.lower() else "wide"
            models_to_evaluate.append((path, rep))
    
    all_rewards = {}
    all_success_rates = {}
    
    for model_path, rep in models_to_evaluate:
        res = evaluate_model(model_path, n_episodes, rep)
        if res:
            label = os.path.basename(model_path).replace(".zip", "")
            all_rewards[label] = res["rewards"]
            all_success_rates[label] = res["success_rate"]
    
    if not all_rewards:
        print("No models were successfully evaluated.")
        return

    # Generate plots
    os.makedirs("results/plots", exist_ok=True)
    plot_rewards(all_rewards, "results/plots")
    plot_success_summary(all_success_rates, "results/plots")
    
    # Save a summary CSV
    summary_data = []
    for label in all_success_rates:
        summary_data.append({
            "model": label,
            "success_rate": all_success_rates[label],
            "avg_reward": np.mean(all_rewards[label])
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv("results/comparison_summary.csv", index=False)
    
    print("\nComparison Complete!")
    print(f"Summary saved to results/comparison_summary.csv")
    print(f"Comparison plots saved to results/plots/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PCGRL agents and compare representations.")
    parser.add_argument("--models", type=str, nargs="+", help="List of model paths to compare.")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes per model.")
    args = parser.parse_args()
    
    run_comparison(args.models, args.episodes)
