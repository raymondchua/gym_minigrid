import unittest

import gym
import gymnasium
import numpy as np
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.wrappers import RGBImgPartialObsWrapper

from minigrid_gridworlds.envs.vertwallbottom5 import (
    GridworldVertWallBottom5View5,
    GridworldVertWallBottom5View5NoGoalVis,
)
from minigrid_gridworlds.envs.vertwallbottom_farama import FaramaVertWallBottomEnv


VIEW5_LEGACY_CLASSES = {
    "MiniGrid-Gridworld-VertWallBottom5View5-v0": GridworldVertWallBottom5View5,
    "MiniGrid-Gridworld-VertWallBottom5View5-NoGoalVis-v0": GridworldVertWallBottom5View5NoGoalVis,
}


class FaramaVertWallBottomTests(unittest.TestCase):
    def test_seeded_layouts_and_rendering(self):
        prefix = "MiniGrid-Gridworld-VertWallBottom"
        variants = [env_id for env_id in gym.envs.registry if env_id.startswith(prefix)]
        self.assertEqual(len(variants), 17)
        for env_id in variants:
            with self.subTest(env_id=env_id):
                if env_id in VIEW5_LEGACY_CLASSES:
                    # Legacy Gym registers these IDs against the seven-tile classes.
                    legacy = VIEW5_LEGACY_CLASSES[env_id]()
                else:
                    legacy = gym.make(env_id, disable_env_checker=True)
                env = RGBImgPartialObsWrapper(
                    gymnasium.make(env_id, render_mode="rgb_array", tile_size=16),
                    tile_size=16,
                )
                self.addCleanup(legacy.close)
                self.addCleanup(env.close)
                old, new = legacy.unwrapped, env.unwrapped
                self.assertIsInstance(new, FaramaVertWallBottomEnv)
                self.assertEqual(new.max_steps, old.max_steps)
                self.assertEqual(new.agent_view_size, old.agent_view_size)

                for seed in (0, 1, 42):
                    old.seed(seed)
                    old_obs, _ = old.reset()
                    obs, _ = env.reset(seed=seed)
                    np.testing.assert_array_equal(new.agent_pos, old.agent_pos)
                    self.assertEqual(new.agent_dir, old.agent_dir)
                    self.assertEqual(new.mission, old.mission)
                    grid, old_grid = new.grid.encode(), old.grid.encode()
                    if new.random_goal:
                        env.reset(seed=seed)
                        np.testing.assert_array_equal(new.grid.encode(), grid)
                        goal = OBJECT_TO_IDX["goal"]
                        candidates = np.argwhere(grid[:, :, 0] == goal)
                        self.assertEqual(len(candidates), 1)
                        self.assertNotIn(tuple(candidates[0]), new.obstacles)
                        terrain = (grid[:, :, 0] != goal) & (old_grid[:, :, 0] != goal)
                        np.testing.assert_array_equal(grid[terrain], old_grid[terrain])
                    else:
                        np.testing.assert_array_equal(grid, old_grid)
                        np.testing.assert_array_equal(new.gen_obs()["image"], old_obs["image"])
                    view = old.agent_view_size * 16
                    self.assertEqual(obs["image"].shape, (view, view, 3))
                    self.assertEqual(env.render().shape, (old.height * 16, old.width * 16, 3))

    def test_rewards_and_time_limit(self):
        cases = (("1", (1.0, -1.0)), ("2-NoGoalVis", (-1.0, 1.0)))
        for suffix, rewards in cases:
            env = gymnasium.make(f"MiniGrid-Gridworld-VertWallBottom{suffix}-v0", max_steps=2)
            self.addCleanup(env.close)
            raw = env.unwrapped
            for (position, direction), reward in zip((((2, 1), 2), ((9, 10), 0)), rewards):
                with self.subTest(suffix=suffix, target_reward=reward):
                    env.reset(seed=0)
                    raw.agent_pos, raw.agent_dir = position, direction
                    self.assertEqual(env.step(raw.actions.forward)[1:4], (reward, True, False))
                    self.assertEqual(raw.agent_pos, position)
            env.reset(seed=0)
            self.assertEqual(env.step(raw.actions.left)[1:4], (0, False, False))
            self.assertEqual(env.step(raw.actions.left)[1:4], (0, False, True))
