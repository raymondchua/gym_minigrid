# Gym_Minigrid

A modular collection of discrete 2D grid-based environments for reinforcement learning research, adapted and extended from MiniGrid.
This variant does not include BabyAI environments, which were designed for language grounding tasks.

This repository contains the environments only.

## Installation

Install the optional Farama dependencies with `python -m pip install -e '.[farama]'`.
Import `minigrid_gridworlds.farama` to register all migrated environments
with Gymnasium.

```python
import gymnasium as gym
import minigrid_gridworlds.farama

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

The demo notebook's selector includes the vertical-wall and L-wall
families. The two `VertWallBottom5View5` IDs use the intended five-tile view.

The registration import also includes `MiniGrid-GridworldEnv2` through
`MiniGrid-GridworldEnv9`, TMaze, SquareArena, and 3x3, plus FourRooms with fixed endpoints
(`MiniGrid-FourRooms-v1`) and the 12-by-12 LavaGap (`MiniGrid-LavaGapS12-v0`).
The latter uses Farama's standard passable gap and reward behavior.

## Tests

After installing the Farama extra, run the regression suite before committing
or pushing changes:

```bash
python -m unittest discover -s tests -v
```

## Citation
If you use these environments in your research, please cite the Minigrid & Miniworld paper.

```bibtex
@inproceedings{MinigridMiniworld23,
  author       = {Maxime Chevalier{-}Boisvert and Bolun Dai and Mark Towers and Rodrigo Perez{-}Vicente and Lucas Willems and Salem Lahlou and Suman Pal and Pablo Samuel Castro and Jordan Terry},
  title        = {Minigrid {\&} Miniworld: Modular {\&} Customizable Reinforcement Learning Environments for Goal-Oriented Tasks},
  booktitle    = {Advances in Neural Information Processing Systems 36, New Orleans, LA, USA},
  month        = {December},
  year         = {2023},
  doi          = {10.52202/075280-3209},
}
```

If you use the custom MiniGrid environments developed for the Simple SF
experiments or reproduce those experiments, please also cite
[*Learning Successor Features the Simple Way*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/597254dc45be8c166d3ccf0ba2d56325-Abstract-Conference.html).

```bibtex
@inproceedings{Chua2024SimpleSF,
  author       = {Chua, Raymond and Ghosh, Arna and Kaplanis, Christos and Richards, Blake A. and Precup, Doina},
  title        = {Learning Successor Features the Simple Way},
  booktitle    = {Advances in Neural Information Processing Systems},
  volume       = {37},
  year         = {2024},
  doi          = {10.52202/079017-1582},
}
```
