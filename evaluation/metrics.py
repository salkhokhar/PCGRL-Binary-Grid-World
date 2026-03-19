import numpy as np
from env.utils import is_connected, get_longest_shortest_path

def get_success_rate(successes: list) -> float:
    """Calculate the percentage of successful episodes."""
    if not successes:
        return 0.0
    return sum(successes) / len(successes) * 100.0

def get_change_percentage(total_changes: int, grid_size: int = 100) -> float:
    """Calculate the percentage of tiles changed in the grid."""
    return (total_changes / grid_size) * 100.0

def evaluate_grid(grid: np.ndarray) -> dict:
    """
    Evaluate a final grid for various metrics.
    """
    return {
        "is_connected": is_connected(grid),
        "longest_path": get_longest_shortest_path(grid),
    }
