import os
import argparse
import random
import numpy as np
import torch as th
from rl.train import train
from rl.config import PPOConfig
from evaluation.evaluate import run_comparison

def set_seed(seed: int):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    th.cuda.manual_seed_all(seed)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

def run_experiment(total_timesteps: int, n_episodes: int, seed: int):
    """Run the full experiment pipeline."""
    print(f"Starting experiment with seed={seed}, steps={total_timesteps}, eval_episodes={n_episodes}")
    set_seed(seed)
    
    # Representations to test
    reps = ["narrow", "wide"]
    
    for rep in reps:
        print(f"\n" + "="*50)
        print(f"TRAINING {rep.upper()} REPRESENTATION")
        print("="*50)
        
        # Configure for this run
        config = PPOConfig()
        config.representation = rep
        config.total_timesteps = total_timesteps
        config.seed = seed
        config.model_name = f"exp_ppo_binary_{rep}_{seed}"
        
        # Run training
        train(config=config)
        
    print(f"\n" + "="*50)
    print("RUNNING COMPARATIVE EVALUATION")
    print("="*50)
    
    # We need to update evaluation to look for the specific experiment models
    # Instead of modifying evaluate.py, we can temporarily hack the model list or just use the defaults if we name them carefully
    # But for a cleaner experiment, we'll call run_comparison with specific model paths
    
    # Let's import evaluate_model and other tools to build a custom comparison here
    from evaluation.evaluate import evaluate_model
    from evaluation.plots import plot_rewards, plot_success_summary
    import pandas as pd
    
    all_rewards = {}
    all_success_rates = {}
    summary_data = []
    
    for rep in reps:
        model_path = f"models/exp_ppo_binary_{rep}_{seed}"
        res = evaluate_model(model_path, n_episodes, rep)
        if res:
            all_rewards[rep] = res["rewards"]
            all_success_rates[rep] = res["success_rate"]
            summary_data.append({
                "representation": rep,
                "success_rate": f"{res['success_rate']:.1f}%",
                "avg_reward": f"{res['avg_reward']:.2f}"
            })
            
    # Generate comparative plots
    os.makedirs("results/exp/plots", exist_ok=True)
    plot_rewards(all_rewards, "results/exp/plots")
    plot_success_summary(all_success_rates, "results/exp/plots")
    
    # Output Table Summary
    print("\n" + "="*50)
    print("EXPERIMENT SUMMARY TABLE")
    print("="*50)
    df_summary = pd.DataFrame(summary_data)
    print(df_summary.to_string(index=False))
    print("="*50)
    
    summary_csv = "results/exp/experiment_summary.csv"
    df_summary.to_csv(summary_csv, index=False)
    print(f"Results saved to {summary_csv}")
    print(f"Comparison plots saved to results/exp/plots/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PCGRL Comparison Experiment")
    parser.add_argument("--steps", type=int, default=1000000, help="Total training timesteps per model.")
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation episodes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    
    args = parser.parse_args()
    
    run_experiment(args.steps, args.episodes, args.seed)
