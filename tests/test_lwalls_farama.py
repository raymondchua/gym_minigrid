import unittest

import gym
import gymnasium
import numpy as np
from minigrid.wrappers import RGBImgPartialObsWrapper

from minigrid_gridworlds.envs.lwalls_farama import FaramaLWallsEnv


class FaramaLWallsTests(unittest.TestCase):
    def test_seeded_layouts_and_episode_rules(self):
        prefixes = (
            "MiniGrid-Gridworld-LWallOnLeft",
            "MiniGrid-Gridworld-InvertedLWallOnRight",
            "MiniGrid-GridworldTwoLWalls-",
        )
        ids = [env_id for env_id in gym.envs.registry if env_id.startswith(prefixes)]
        self.assertEqual(len(ids), 14)
        for env_id in ids:
            with self.subTest(env_id=env_id):
                legacy = gym.make(env_id, disable_env_checker=True)
                env = RGBImgPartialObsWrapper(
                    gymnasium.make(env_id, render_mode="rgb_array", tile_size=16),
                    tile_size=16,
                )
                self.addCleanup(legacy.close)
                self.addCleanup(env.close)
                old, new = legacy.unwrapped, env.unwrapped
                self.assertIsInstance(new, FaramaLWallsEnv)
                self.assertEqual(new.max_steps, old.max_steps)

                for seed in (0, 1, 42):
                    old.seed(seed)
                    old_obs, _ = old.reset()
                    obs, _ = env.reset(seed=seed)
                    np.testing.assert_array_equal(new.grid.encode(), old.grid.encode())
                    np.testing.assert_array_equal(new.gen_obs()["image"], old_obs["image"])
                    np.testing.assert_array_equal(new.agent_pos, old.agent_pos)
                    self.assertEqual(new.agent_dir, old.agent_dir)

                self.assertEqual(obs["image"].shape, (112, 112, 3))
                self.assertEqual(env.render().shape, (old.height * 16, old.width * 16, 3))
                for goal in new.goal_pos:
                    env.reset(seed=0)
                    x, y = goal["x"], goal["y"]
                    new.agent_pos, new.agent_dir = ((x + 1, y), 2) if x == 1 else ((x - 1, y), 0)
                    self.assertEqual(env.step(new.actions.forward)[1:4], (1.0, True, False))
                env.reset(seed=0)
                new.step_count = new.max_steps - 1
                self.assertEqual(env.step(new.actions.left)[1:4], (0, False, True))

    def test_lava_ends_episode_without_reward(self):
        env = gymnasium.make("MiniGrid-GridworldTwoLWalls-GoalLeft-v0")
        self.addCleanup(env.close)
        env.reset(seed=0)
        env.unwrapped.agent_pos, env.unwrapped.agent_dir = (2, 3), 1
        self.assertEqual(env.step(env.unwrapped.actions.forward)[1:4], (0, True, False))
