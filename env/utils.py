import collections
import numpy as np
from typing import List, Tuple, Set

def get_empty_tiles(grid: np.ndarray) -> List[Tuple[int, int]]:
    """Get coordinates of all empty tiles (value 0)."""
    coords = np.argwhere(grid == 0)
    return [tuple(c) for c in coords]

def is_connected(grid: np.ndarray) -> bool:
    """Check if all empty tiles (0) are connected using BFS."""
    empty_tiles = get_empty_tiles(grid)
    if not empty_tiles:
        return True
    
    start_node = empty_tiles[0]
    visited = {start_node}
    queue = collections.deque([start_node])
    
    rows, cols = grid.shape
    
    while queue:
        r, c = queue.popleft()
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                if (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
    
    return len(visited) == len(empty_tiles)

def get_longest_shortest_path(grid: np.ndarray) -> int:
    """
    Calculate the longest shortest path between any two empty tiles.
    Returns 0 if fewer than 2 empty tiles exist.
    """
    empty_tiles = get_empty_tiles(grid)
    if len(empty_tiles) < 2:
        return 0
    
    rows, cols = grid.shape
    max_dist = 0
    
    # Run BFS from every empty tile to find max shortest path
    for start_node in empty_tiles:
        distances = {start_node: 0}
        queue = collections.deque([start_node])
        
        while queue:
            r, c = queue.popleft()
            curr_dist = distances[(r, c)]
            max_dist = max(max_dist, curr_dist)
            
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                    if (nr, nc) not in distances:
                        distances[(nr, nc)] = curr_dist + 1
                        queue.append((nr, nc))
                        
    return max_dist

def get_score(grid: np.ndarray) -> float:
    """
    Calculate a score for the grid.
    Score = longest shortest path + bonus if connected.
    """
    path_len = get_longest_shortest_path(grid)
    connected = is_connected(grid)
    
    # Connection bonus could be the number of empty tiles or a fixed value.
    # Let's say a bonus of 5.0 if connected.
    bonus = 5.0 if connected and len(get_empty_tiles(grid)) > 0 else 0.0
    
    return float(path_len) + bonus
