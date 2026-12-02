# Gym_Minigrid

A modular collection of discrete 2D grid-based environments for reinforcement learning research, adapted and extended from MiniGrid.
This variant does not include BabyAI environments, which were designed for language grounding tasks.

This repository contains the environments only.

## Installation

Install the optional Farama dependencies with `python -m pip install -e '.[farama]'`.
Import the Empty extension to register the custom variants with Gymnasium.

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

The custom `env1` and `env2` variants keep their existing IDs. Gymnasium uses
Farama's standard environments for the shared Empty IDs. For the local versions
with a fixed `1.0` success reward and their original step limits, replace
`MiniGrid-Empty-` with `MiniGrid-Gridworld-Empty-` in these five IDs:

- `MiniGrid-Empty-Random-5x5-v0`
- `MiniGrid-Empty-6x6-v0`
- `MiniGrid-Empty-Random-6x6-v0`
- `MiniGrid-Empty-8x8-v0`
- `MiniGrid-Empty-16x16-v0`

Import `minigrid_gridworlds.envs.wallholecenter_farama` to register the seven
WallHoleCenter and Center variants with Gymnasium under their existing
`MiniGrid-Gridworld-*` IDs.

Import `minigrid_gridworlds.envs.vertwalltop_farama` to register the 24
vertical top-wall variants, including the smaller agent-view variants, with
Gymnasium under their existing IDs.

Import `minigrid_gridworlds.envs.vertwallbottom_farama` to register the 17
vertical bottom-wall variants with Gymnasium under their existing IDs. The
two `VertWallBottom5View5` IDs use the intended five-tile view.

Import `minigrid_gridworlds.envs.lwalls_farama` to register the 14 LWallOnLeft,
InvertedLWallOnRight, and TwoLWalls variants under their existing IDs.
The demo notebook's wall-layout selector includes all three families.

## Tests

After installing the Farama extra, run the regression suite before committing
or pushing changes:

```bash
python -m unittest discover -s tests -v
```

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
