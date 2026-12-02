import unittest

import gym
import gymnasium
import numpy as np
from minigrid.envs import FourRoomsEnv, LavaGapEnv
from minigrid.wrappers import RGBImgPartialObsWrapper

from minigrid_gridworlds.envs.custom_farama import FaramaCustomEnv


class FaramaCustomTests(unittest.TestCase):
    def test_seeded_layouts_and_episode_rules(self):
        prefixes = tuple(f"MiniGrid-GridworldEnv{layout}-" for layout in range(2, 10))
        prefixes += ("MiniGrid-TMaze-", "MiniGrid-SquareArena-", "MiniGrid-3x3-")
        ids = [env_id for env_id in gym.envs.registry if env_id.startswith(prefixes)]
        self.assertEqual(len(ids), 30)
        for env_id in ids:
            with self.subTest(env_id=env_id):
                legacy = gym.make(env_id, disable_env_checker=True)
                env = RGBImgPartialObsWrapper(
                    gymnasium.make(env_id, render_mode="rgb_array", highlight=False, tile_size=16),
                    tile_size=16,
                )
                self.addCleanup(legacy.close)
                self.addCleanup(env.close)
                old, new = legacy.unwrapped, env.unwrapped
                self.assertIsInstance(new, FaramaCustomEnv)
                self.assertEqual(new.max_steps, old.max_steps)
                self.assertEqual(new.agent_start_pos, old.agent_start_pos)
                for seed in (0, 1, 42):
                    old.seed(seed)
                    old_obs, _ = old.reset()
                    obs, _ = env.reset(seed=seed)
                    np.testing.assert_array_equal(new.grid.encode(), old.grid.encode())
                    np.testing.assert_array_equal(new.gen_obs()["image"], old_obs["image"])
                    np.testing.assert_array_equal(new.agent_pos, old.agent_pos)
                    self.assertEqual(new.agent_dir, old.agent_dir)
                    self.assertEqual(new.mission, old.mission)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(obs["image"].shape, (112, 112, 3))

                x, y = new.goal_pos
                new.agent_pos, new.agent_dir = ((x, y + 1), 3) if y == 1 else ((x, y - 1), 1)
                rgb = env.render()
                self.assertEqual(rgb.shape, (old.height * 16, old.width * 16, 3))
                expected_color = (0, 255, 0) if old.show_goal else (0, 0, 0)
                self.assertEqual(tuple(rgb[16 * y + 8, 16 * x + 8]), expected_color)
                self.assertEqual(env.step(new.actions.forward)[1:4], (1.0, True, False))
                env.reset(seed=0)
                new.step_count = new.max_steps - 1
                self.assertEqual(env.step(new.actions.left)[1:4], (0, False, True))

    def test_four_rooms_has_fixed_endpoints(self):
        env = gymnasium.make("MiniGrid-FourRooms-v1")
        self.addCleanup(env.close)
        raw = env.unwrapped
        self.assertIsInstance(raw, FourRoomsEnv)
        obs, _ = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual((raw.width, raw.height, raw.max_steps), (19, 19, 100))
        self.assertEqual(tuple(raw.agent_pos), (1, 1))
        self.assertEqual(raw.grid.get(17, 17).type, "goal")
        raw.agent_pos, raw.agent_dir = (16, 17), 0
        _, reward, terminated, truncated, _ = env.step(raw.actions.forward)
        self.assertGreater(reward, 0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_lava_gap_has_a_seeded_opening(self):
        env = gymnasium.make("MiniGrid-LavaGapS12-v0")
        self.addCleanup(env.close)
        raw = env.unwrapped
        self.assertIsInstance(raw, LavaGapEnv)
        gap = None
        for _ in range(2):
            obs, _ = env.reset(seed=42)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual((raw.width, raw.height, raw.max_steps), (12, 12, 576))
            x, y = raw.gap_pos
            if gap is not None:
                self.assertEqual((x, y), gap)
            gap = (x, y)
            self.assertIsNone(raw.grid.get(x, y))
            for row in range(1, raw.height - 1):
                if row != y:
                    self.assertEqual(raw.grid.get(x, row).type, "lava")
            raw.agent_pos, raw.agent_dir = (x - 1, y), 0
            self.assertEqual(env.step(raw.actions.forward)[1:4], (0, False, False))
            self.assertEqual(tuple(raw.agent_pos), (x, y))
