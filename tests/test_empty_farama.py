import unittest

import gym
import gymnasium
import numpy as np
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.envs import EmptyEnv
from minigrid.wrappers import ImgObsWrapper, RGBImgPartialObsWrapper

from minigrid_gridworlds.envs.empty_farama import FaramaEmptyEnv


SHARED_SUFFIXES = ("Random-5x5", "6x6", "Random-6x6", "8x8", "16x16")


class FaramaEmptyTests(unittest.TestCase):
    def test_shared_ids_use_upstream_environments(self):
        for suffix in SHARED_SUFFIXES:
            env_id = f"MiniGrid-Empty-{suffix}-v0"
            with self.subTest(env_id=env_id):
                env = gymnasium.make(env_id)
                self.addCleanup(env.close)
                self.assertIsInstance(env.unwrapped, EmptyEnv)

    def test_local_variants_preserve_legacy_configuration_and_episode_rules(self):
        legacy_ids = [
            env_id for env_id in gym.envs.registry if env_id.startswith("MiniGrid-Empty-")
        ]
        self.assertEqual(len(legacy_ids), 15)
        for legacy_id in legacy_ids:
            with self.subTest(env_id=legacy_id):
                suffix = legacy_id[len("MiniGrid-Empty-") : -len("-v0")]
                prefix = "MiniGrid-Gridworld-Empty" if suffix in SHARED_SUFFIXES else "MiniGrid-Empty"
                env = gymnasium.make(f"{prefix}-{suffix}-v0")
                self.addCleanup(env.close)
                legacy = gym.make(legacy_id, disable_env_checker=True)
                self.addCleanup(legacy.close)
                new, old = env.unwrapped, legacy.unwrapped
                self.assertIsInstance(new, FaramaEmptyEnv)
                for attribute in ("width", "height", "max_steps", "show_goal", "agent_start_pos"):
                    self.assertEqual(getattr(new, attribute), getattr(old, attribute), attribute)

                obs, _ = env.reset(seed=0)
                self.assertTrue(env.observation_space.contains(obs))
                start = tuple(new.agent_pos), new.agent_dir
                if old.agent_start_pos is not None:
                    self.assertEqual(start, (old.agent_start_pos, old.agent_start_dir))
                env.reset(seed=0)
                self.assertEqual((tuple(new.agent_pos), new.agent_dir), start)

                if old.goal_pos is None:
                    x, y = old.width - 2, old.height - 2
                else:
                    x, y = old.goal_pos["x"], old.goal_pos["y"]
                color = 1 if old.show_goal else 6
                goal_code = (OBJECT_TO_IDX["goal"], color, 0)
                self.assertEqual(new.grid.get(x, y).encode(), goal_code)
                new.agent_pos = (x + 1, y) if x == 1 else (x - 1, y)
                new.agent_dir = 2 if x == 1 else 0
                self.assertTrue(np.any(np.all(new.gen_obs()["image"] == goal_code, axis=-1)))
                self.assertEqual(env.step(new.actions.forward)[1:4], (1.0, True, False))

                env.reset(seed=0)
                new.step_count = old.max_steps - 1
                self.assertEqual(env.step(new.actions.left)[1:4], (0, False, True))

    def test_rgb_wrappers_show_goal_only_in_visible_variant(self):
        variants = (
            ("MiniGrid-Empty-5x5-env1-v0", True),
            ("MiniGrid-Empty-Random-5x5-env1-NoGoalVis-v0", False),
        )
        for env_id, visible in variants:
            with self.subTest(env_id=env_id):
                base = gymnasium.make(env_id)
                env = ImgObsWrapper(RGBImgPartialObsWrapper(base, tile_size=32))
                self.addCleanup(env.close)
                image, _ = env.reset(seed=0)
                self.assertEqual(image.shape, (224, 224, 3))
                red, green, blue = image.astype(int).transpose(2, 0, 1)
                self.assertEqual(bool(np.any((green - red > 100) & (green - blue > 100))), visible)
