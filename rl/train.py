import os
import gymnasium as gym
import torch as th
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticCnnPolicy

from env.binary_env import BinaryPCGRLEnv
from rl.config import PPOConfig
from models.network import CustomCNN

# CustomCNN moved to models.network.py

def train(config: PPOConfig = None):
    # Load configuration
    if config is None:
        config = PPOConfig()
    
    # Create directories
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(config.model_dir, exist_ok=True)
    
    # Initialize environment
    print(f"Initializing {config.representation} environment...")
    env = BinaryPCGRLEnv(representation_type=config.representation)
    
    # Wrap environment with Monitor
    env = Monitor(env, filename=None)
    
    # Seed control
    env.reset(seed=config.seed)
    
    # SB3 requires a vectorized environment
    vec_env = DummyVecEnv([lambda: env])
    
    # Policy keyword arguments for custom CNN
    policy_kwargs = {
        "features_extractor_class": CustomCNN,
        "features_extractor_kwargs": {"features_dim": 128},
        "normalize_images": False
    }
    
    # Initialize PPO model
    # Use ActorCriticCnnPolicy explicitly to ensure our policy_kwargs are handled correctly
    model = PPO(
        policy=ActorCriticCnnPolicy,
        env=vec_env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        gamma=config.gamma,
        ent_coef=config.ent_coef,
        tensorboard_log=config.log_dir,
        verbose=1,
        seed=config.seed,
        device="auto",
        policy_kwargs=policy_kwargs
    )
    
    # Set up checkpointing
    checkpoint_callback = CheckpointCallback(
        save_freq=config.save_freq,
        save_path=config.model_dir,
        name_prefix=f"ppo_binary_{config.representation}"
    )
    
    print(f"Starting training for {config.total_timesteps} steps...")
    
    try:
        model.learn(
            total_timesteps=config.total_timesteps,
            callback=checkpoint_callback,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("Training interrupted.")
    
    # Save the final model
    model_name = config.model_name if config.model_name else f"ppo_binary_{config.representation}_final"
    final_path = os.path.join(config.model_dir, model_name)
    model.save(final_path)
    print(f"Training complete. Final model saved to {final_path}")

if __name__ == "__main__":
    train()
