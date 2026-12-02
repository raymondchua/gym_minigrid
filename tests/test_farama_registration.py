import subprocess
import sys
import textwrap
import unittest


class FaramaRegistrationTests(unittest.TestCase):
    def test_single_import_loads_all_legacy_ids(self):
        # Other tests import individual families. Use a fresh registry here.
        script = textwrap.dedent("""
            import warnings

            import gymnasium as gym
            import minigrid_gridworlds.farama
            from minigrid_gridworlds import env_list

            assert len(env_list) >= 174, len(env_list)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                for env_id in env_list:
                    try:
                        env = gym.make(env_id)
                        try:
                            obs, _ = env.reset(seed=42)
                            assert env.observation_space.contains(obs)
                            env.step(env.unwrapped.actions.left)
                        finally:
                            env.close()
                    except Exception as error:
                        raise AssertionError(f"{env_id} failed the Gymnasium smoke check") from error
        """)
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
