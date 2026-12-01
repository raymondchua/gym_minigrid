# Gym_Minigrid

A modular collection of discrete 2D grid-based environments for reinforcement learning research, adapted and extended from MiniGrid.
This variant does not include BabyAI environments, which were designed for language grounding tasks.

This repository contains the environments only.

## Installation

Install the optional Farama dependencies with `python -m pip install -e '.[farama]'`.
Import the pilot module to register the two Empty env1 variants with Gymnasium.

```python
import gymnasium as gym
import minigrid_gridworlds.envs.empty_farama

env = gym.make("MiniGrid-Empty-5x5-env1-v0")
observation, info = env.reset(seed=42)
env.close()
```

Use `MiniGrid-Empty-Random-5x5-env1-NoGoalVis-v0` for the hidden-goal variant.
It preserves the legacy black color index `6` in encoded observations.
Wrappers that decode colors using Farama's palette need to handle that index.

## Citation
If you use this code, please cite the original MiniGrid environment by Maxime Chevalier-Boisvert.
```bibtex
@inproceedings{MinigridMiniworld23,
  author       = {Maxime Chevalier{-}Boisvert and Bolun Dai and Mark Towers and Rodrigo Perez{-}Vicente and Lucas Willems and Salem Lahlou and Suman Pal and Pablo Samuel Castro and Jordan Terry},
  title        = {Minigrid {\&} Miniworld: Modular {\&} Customizable Reinforcement Learning Environments for Goal-Oriented Tasks},
  booktitle    = {Advances in Neural Information Processing Systems 36, New Orleans, LA, USA},
  month        = {December},
  year         = {2023},
}
```
