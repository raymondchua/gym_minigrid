import unittest

import gym
import gymnasium
import numpy as np
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.wrappers import RGBImgPartialObsWrapper

from minigrid_gridworlds.envs.vertwalltop_farama import FaramaVertWallTopEnv


class FaramaVertWallTopTests(unittest.TestCase):
    def test_layouts_match_legacy_and_render(self):
        variants = [
            env_id for env_id in gym.envs.registry
            if env_id.startswith("MiniGrid-Gridworld-VertWallTop")
        ]
        self.assertEqual(len(variants), 24)
        for env_id in variants:
            with self.subTest(env_id=env_id):
                env = RGBImgPartialObsWrapper(
                    gymnasium.make(env_id, render_mode="rgb_array", tile_size=16),
                    tile_size=16,
                )
                self.addCleanup(env.close)
                legacy = gym.make(env_id, disable_env_checker=True)
                self.addCleanup(legacy.close)
                new, old = env.unwrapped, legacy.unwrapped
                self.assertIsInstance(new, FaramaVertWallTopEnv)
                self.assertEqual(new.max_steps, old.max_steps)
                self.assertEqual(new.agent_view_size, old.agent_view_size)

                for seed in (0, 1, 42):
                    old.seed(seed)
                    old_obs, _ = old.reset()
                    obs, _ = env.reset(seed=seed)
                    np.testing.assert_array_equal(new.agent_pos, old.agent_pos)
                    self.assertEqual(new.agent_dir, old.agent_dir)
                    self.assertEqual(new.mission, old.mission)
                    grid = new.grid.encode()
                    old_grid = old.grid.encode()
                    if "VertWallTop7-RandomGoal" in env_id:
                        # The legacy version draws the goal from NumPy's global RNG.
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

    def test_box_rewards_and_time_limit(self):
        cases = (
            ("1", (1.0, -1.0)),
            ("1-NoGoalVis", (1.0, -1.0)),
            ("2", (-1.0, 1.0)),
            ("3-NoGoalVis", (1.0, -1.0)),
        )
        for suffix, rewards in cases:
            env = gymnasium.make(f"MiniGrid-Gridworld-VertWallTop{suffix}-v0", max_steps=2)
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
