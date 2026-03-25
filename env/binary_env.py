import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Any, Tuple, Optional, Union

from env.utils import get_score
from env.representation import Representation, NarrowRepresentation, WideRepresentation

class BinaryPCGRLEnv(gym.Env):
    """
    Gymnasium environment for a Binary Grid World (10x10).
    Tiles: 0 = empty, 1 = wall.
    """
    def __init__(self, representation_type: str = "narrow"):
        super().__init__()
        
        self.width = 10
        self.height = 10
        self.n_tiles = 2 # 0: empty, 1: wall
        self.max_changes = 20 # 20% of 10x10
        self.max_steps = 100 # Maximum total steps allowed
        
        # Select representation
        if representation_type.lower() == "narrow":
            self.representation = NarrowRepresentation(self.width, self.height, self.n_tiles)
        elif representation_type.lower() == "wide":
            self.representation = WideRepresentation(self.width, self.height, self.n_tiles)
        else:
            raise ValueError(f"Unknown representation type: {representation_type}")
            
        self.action_space = self.representation.get_action_space()
        
        # Observation is one-hot encoded (2, 10, 10)
        self.observation_space = spaces.Box(
            low=0, high=1, 
            shape=(self.n_tiles, self.height, self.width), 
            dtype=np.float32
        )
        
        self.grid = np.zeros((self.height, self.width), dtype=np.int32)
        self.changes = 0
        self.last_score = 0.0

    def _get_one_hot_grid(self) -> np.ndarray:
        """Convert the grid to a one-hot encoded observation (n_tiles, height, width)."""
        one_hot = np.zeros((self.n_tiles, self.height, self.width), dtype=np.float32)
        for t in range(self.n_tiles):
            one_hot[t, :, :] = (self.grid == t).astype(np.float32)
        return one_hot

    def _get_obs(self) -> np.ndarray:
        return self._get_one_hot_grid()

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        
        # Initialize grid randomly or all zeros. Let's start with random.
        # Following typical PCGRL, we might start with a specific distribution.
        # For simple version, let's just make it all 1s (walls) and agent makes paths.
        self.grid = self.np_random.integers(low=0, high=self.n_tiles, size=(self.height, self.width), dtype=np.int32)
        
        self.representation.reset(self.grid)
        self.changes = 0
        self.steps = 0
        self.last_score = get_score(self.grid)
        
        obs = self._get_obs()
        info = {"changes": self.changes, "score": self.last_score}
        
        return obs, info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        # Update grid through representation
        self.grid, modified = self.representation.update(action, self.grid)
        
        self.steps += 1
        if modified:
            self.changes += 1
            
        # Calculate reward
        new_score = get_score(self.grid)
        reward = new_score - self.last_score
        self.last_score = new_score
        
        # End episode after max changes or max steps
        terminated = self.changes >= self.max_changes or self.steps >= self.max_steps
        truncated = False
        
        obs = self._get_obs()
        info = {
            "changes": self.changes, 
            "score": self.last_score,
            "is_narrow": isinstance(self.representation, NarrowRepresentation)
        }
        
        if info["is_narrow"]:
            info["curr_pos"] = self.representation.curr_pos

        return obs, float(reward), terminated, truncated, info

if __name__ == "__main__":
    # Test block
    print("Testing BinaryPCGRLEnv with Narrow Representation...")
    env_narrow = BinaryPCGRLEnv(representation_type="narrow")
    obs, info = env_narrow.reset()
    print(f"Initial Score: {info['score']}")
    
    for i in range(10):
        action = env_narrow.action_space.sample()
        obs, reward, terminated, truncated, info = env_narrow.step(action)
        print(f"Step {i+1}: Action={action}, Reward={reward:.2f}, Done={terminated}, Changes={info['changes']}, Score={info['score']:.2f}")
        if terminated:
            break
            
    print("\nTesting BinaryPCGRLEnv with Wide Representation...")
    env_wide = BinaryPCGRLEnv(representation_type="wide")
    obs, info = env_wide.reset()
    print(f"Initial Score: {info['score']}")
    
    for i in range(10):
        action = env_wide.action_space.sample()
        obs, reward, terminated, truncated, info = env_wide.step(action)
        print(f"Step {i+1}: Action={action}, Reward={reward:.2f}, Done={terminated}, Changes={info['changes']}, Score={info['score']:.2f}")
        if terminated:
            break
