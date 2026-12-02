import unittest

import gym
import gymnasium
import numpy as np

from minigrid_gridworlds.envs.wallholecenter_farama import FaramaWallHoleCenterEnv


class FaramaWallHoleCenterTests(unittest.TestCase):
    def test_seeded_layouts_match_legacy_variants(self):
        variants = (
            "WallHoleCenter",
            "WallHoleCenter-RandomGoal",
            "WallHoleCenter-NoGoalVis",
            "WallHoleCenter-20x20",
            "WallHoleCenter-RandomGoal-20x20",
            "Center-20x20",
            "Center-RandomGoal-20x20",
        )
        for name in variants:
            env_id = f"MiniGrid-Gridworld-{name}-v0"
            env = gymnasium.make(env_id)
            self.addCleanup(env.close)
            legacy = gym.make(env_id, disable_env_checker=True)
            self.addCleanup(legacy.close)
            new, old = env.unwrapped, legacy.unwrapped
            self.assertIsInstance(new, FaramaWallHoleCenterEnv)
            goals = set()
            for seed in (0, 1, 42):
                with self.subTest(env_id=env_id, seed=seed):
                    old.seed(seed)
                    old.reset()
                    obs, _ = env.reset(seed=seed)
                    self.assertTrue(env.observation_space.contains(obs))
                    np.testing.assert_array_equal(new.grid.encode(), old.grid.encode())
                    np.testing.assert_array_equal(new.agent_pos, old.agent_pos)
                    self.assertEqual(new.agent_dir, old.agent_dir)
                    self.assertEqual(new.goal_pos, old.goal_pos)
                    self.assertEqual(new.max_steps, old.max_steps)
                    goal = (new.goal_pos["x"], new.goal_pos["y"])
                    goals.add(goal)
                    if new.random_goal:
                        self.assertNotEqual(goal, tuple(new.agent_pos))
            self.assertEqual(len(goals) > 1, new.random_goal)

    def test_goal_lava_and_time_limit(self):
        for suffix, goal_color in (("", (0, 255, 0)), ("-NoGoalVis", (0, 0, 0))):
            with self.subTest(suffix=suffix):
                env = gymnasium.make(
                    f"MiniGrid-Gridworld-WallHoleCenter{suffix}-v0",
                    render_mode="rgb_array",
                    highlight=False,
                    tile_size=32,
                    max_steps=4,
                )
                self.addCleanup(env.close)
                raw = env.unwrapped
                env.reset(seed=0)
                raw.agent_pos, raw.agent_dir = (5, 6), 0
                self.assertEqual(tuple(env.render()[208, 208]), goal_color)
                self.assertEqual(env.step(raw.actions.forward)[1:4], (1.0, True, False))

                env.reset(seed=0)
                raw.agent_pos, raw.agent_dir = (2, 3), 1
                self.assertEqual(env.step(raw.actions.forward)[1:4], (0, True, False))

                env.reset(seed=0)
                for step in range(4):
                    self.assertEqual(env.step(raw.actions.left)[1:4], (0, False, step == 3))
