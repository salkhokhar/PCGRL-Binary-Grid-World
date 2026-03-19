# Simplified PCGRL (Binary Grid World)

This project implements a Procedural Content Generation via Reinforcement Learning (PCGRL) environment using Gymnasium and Stable-Baselines3. The goal is to train an agent to modify a 10x10 binary grid (walls and empty spaces) to maximize connectivity and path length.

## Overview

Procedural Content Generation (PCG) is traditionally done using algorithms like cellular automata or Perlin noise. PCGRL treats content generation as an iterative game where an agent is rewarded for making "good" changes to a level.

### Narrow vs Wide Representations

This project supports two ways for the agent to interact with the grid:

1.  **Narrow Representation**: 
    - At each step, the environment picks a **random coordinate** for the agent.
    - The agent only decides what to put at that specific spot (Empty, Wall, or No-op).
    - This is simpler to learn but the agent cannot choose where to move.

2.  **Wide Representation**:
    - The agent chooses **both the coordinate (x, y) and the tile type** in one action.
    - This gives the agent full control but results in a much larger action space, making it harder to train initially.

---

## Folder Structure

```
.
├── env/                # Core Environment Logic
│   ├── binary_env.py   # Main Gymnasium environment
│   ├── representation.py # Narrow & Wide logic
│   └── utils.py        # Pathfinding (BFS) and scoring
├── rl/                 # Reinforcement Learning
│   ├── train.py        # PPO training script
│   └── config.py       # Hyperparameters (LR, batch size, etc.)
├── evaluation/         # Performance Analysis
│   ├── evaluate.py     # Comparative evaluation loop
│   ├── metrics.py      # Success rate and path metrics
│   └── plots.py        # Matplotlib visualization
├── models/             # Saved .zip models and network architecture
│   └── network.py      # Custom CNN for 10x10 grids
├── results/            # Training logs (TensorBoard) and plots
├── experiment.py       # Unified script to run full experiments
├── README.md           # This file
└── requirements.txt    # Project dependencies
```

---

## Setup Instructions

1.  **Install Python 3.8+**
2.  **Clone this repository** (or copy the files into a folder).
3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

---

## How to Use

### 1. Run a Quick Experiment
The best way to start! This script automates everything: it trains both Narrow and Wide models one after another, evaluates them, and puts the results in a summary table.
```bash
python experiment.py --steps 100000 --episodes 50
```

### 2. Manual Training
Use this if you want to train **only one** specific representation for a long time. You can change whether it's "narrow" or "wide" inside `rl/config.py`.
```bash
python -m rl.train
```
*Note: Using `-m` tells Python to run the file as a module, which helps it find all the other folders correctly.*

### 3. Evaluation
Use this after you have already trained your models. By default, it compares the latest `narrow` and `wide` final models.
```bash
python -m evaluation.evaluate --episodes 100
```

**Evaluating Specific Checkpoints**:
If you want to compare earlier versions (checkpoints), you can pass a list of paths:
```bash
python -m evaluation.evaluate --models models/ppo_binary_narrow_200000_steps.zip models/ppo_binary_narrow_400000_steps.zip
```
*Note: The script automatically detects if a model is "narrow" or "wide" by looking for keywords in the filename.*

### 4. Direct Environment Test
This is a **developer tool** to see how the "game" works. It runs the environment with random moves and prints the board and rewards directly to your terminal. It's great for seeing how the connectivity rules work without waiting for AI to train.
```bash
python -m env.binary_env
```

---

## Viewing Results

- **Console**: A summary table will be printed at the end of an experiment.
- **CSV**: Detailed metrics are saved to `results/exp/experiment_summary.csv`.
- **Plots**: Visual comparison of rewards and success rates can be found in `results/exp/plots/`.
- **TensorBoard**: To see real-time training curves:
  ```bash
  tensorboard --logdir results/tb/
  ```
