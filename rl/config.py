from dataclasses import dataclass

@dataclass
class PPOConfig:
    # Environment
    representation: str = "narrow" # "narrow" or "wide"
    seed: int = 42
    model_name: str = None # Optional custom name
    
    # Hyperparameters
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    gamma: float = 0.99
    ent_coef: float = 0.01
    
    # Training
    total_timesteps: int = 1_000_000
    save_freq: int = 100_000 # Save every 100k steps
    
    # Logging
    log_dir: str = "results/tb/"
    model_dir: str = "models/"
