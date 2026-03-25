from abc import ABC, abstractmethod
from typing import Tuple, Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class Representation(ABC):
    """
    Base class for PCGRL representations.
    Handles how actions are mapped to grid changes.
    """
    def __init__(self, width: int, height: int, n_tiles: int):
        self.width = width
        self.height = height
        self.n_tiles = n_tiles

    @abstractmethod
    def get_action_space(self) -> gym.Space:
        pass

    @abstractmethod
    def get_observation_space(self) -> gym.Space:
        pass

    @abstractmethod
    def update(self, action: Any, grid: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Apply action to grid. Returns (new_grid, modified).
        """
        pass

    @abstractmethod
    def reset(self, grid: np.ndarray):
        """Reset representation state if any."""
        pass

class NarrowRepresentation(Representation):
    """
    Narrow Representation:
    At each step, a random (x, y) is chosen by the environment.
    Agent chooses: 0=no-op, 1=empty, 2=wall.
    """
    def __init__(self, width: int, height: int, n_tiles: int):
        super().__init__(width, height, n_tiles)
        self.curr_pos = (0, 0)

    def get_action_space(self) -> gym.Space:
        # 0: no-op, 1: set empty (0), 2: set wall (1)
        return spaces.Discrete(3)

    def get_observation_space(self) -> gym.Space:
        # Observation is the one-hot grid (n_tiles, height, width) 
        # plus the current position (x, y). 
        # But per requirements, the main observation is (2, 10, 10).
        # We might need to handle the "current position" separately if it's meant to be in the observation.
        # Requirements say: Shape: (2, 10, 10). 
        # For Narrow, we might want to highlight the current pos in a separate channel or just let the agent know where it is.
        # However, following the requirement exactly (2, 10, 10), maybe the "current pos" is implicit or we should add it.
        # I'll stick to (2, 10, 10) for now and see if I should add a channel for the cursor.
        return spaces.Box(low=0, high=1, shape=(self.n_tiles, self.height, self.width), dtype=np.float32)

    def update(self, action: int, grid: np.ndarray) -> Tuple[np.ndarray, bool]:
        x, y = self.curr_pos
        modified = False
        
        if action == 1: # set empty
            if grid[y, x] != 0:
                grid[y, x] = 0
                modified = True
        elif action == 2: # set wall
            if grid[y, x] != 1:
                grid[y, x] = 1
                modified = True
        
        # Move to a new random position for the next step
        self.curr_pos = (np.random.randint(0, self.width), np.random.randint(0, self.height))
        
        return grid, modified

    def reset(self, grid: np.ndarray):
        self.curr_pos = (np.random.randint(0, self.width), np.random.randint(0, self.height))

class WideRepresentation(Representation):
    """
    Wide Representation:
    Agent directly selects: (x, y, tile_type)
    Action space: Discrete(width * height * 2)
    """
    def __init__(self, width: int, height: int, n_tiles: int):
        super().__init__(width, height, n_tiles)

    def get_action_space(self) -> gym.Space:
        # x * height + y + type * (width * height)
        return spaces.Discrete(self.width * self.height * self.n_tiles)

    def get_observation_space(self) -> gym.Space:
        return spaces.Box(low=0, high=1, shape=(self.n_tiles, self.height, self.width), dtype=np.float32)

    def update(self, action: int, grid: np.ndarray) -> Tuple[np.ndarray, bool]:
        # action = type * (W * H) + x * H + y
        n_cells = self.width * self.height
        tile_type = action // n_cells
        remaining = action % n_cells
        x = remaining // self.height
        y = remaining % self.height
        
        modified = False
        if grid[y, x] != tile_type:
            grid[y, x] = tile_type
            modified = True
            
        return grid, modified

    def reset(self, grid: np.ndarray):
        pass
