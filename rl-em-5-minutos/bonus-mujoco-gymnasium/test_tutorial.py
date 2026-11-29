import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from demo import native_demo, pd_policy, rollout
from slider import SliderEnv, make_slider


class TutorialTest(unittest.TestCase):
    def test_native_physics(self):
        time, position = native_demo()
        self.assertAlmostEqual(time, 0.5)
        self.assertGreater(position, 0.0)

    def test_gymnasium_checker(self):
        env = SliderEnv()
        self.addCleanup(env.close)
        check_env(env, skip_render_check=True)

    def test_seed_and_action_contract(self):
        env = SliderEnv()
        self.addCleanup(env.close)
        a, _ = env.reset(seed=7)
        b, _ = env.reset(seed=7)
        np.testing.assert_array_equal(a, b)
        for invalid in ([1.1], [0, 0], [np.nan]):
            with self.assertRaises(ValueError):
                env.step(invalid)
        before = env.data.time
        obs, _, _, _, _ = env.step([0.4])
        self.assertTrue(env.observation_space.contains(obs))
        self.assertAlmostEqual(env.data.time - before, 0.04)

    def test_time_limit_and_bootstrap(self):
        env = make_slider(max_episode_steps=1)
        self.addCleanup(env.close)
        env.reset(seed=42)
        _, _, terminated, truncated, _ = env.step([0.0])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(float(not terminated), 1.0)

    def test_closed_loop_controller(self):
        env = make_slider()
        self.addCleanup(env.close)
        for seed in (7, 23, 42):
            result = rollout(env, pd_policy, seed)
            self.assertTrue(result["success"], result)
            self.assertTrue(result["terminated"])
            self.assertFalse(result["truncated"])

    def test_hopper_environment(self):
        env = gym.make("Hopper-v5", max_episode_steps=3)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.action_space.shape, (3,))
        next_obs, reward, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=env.action_space.dtype))
        self.assertTrue(env.observation_space.contains(next_obs))
        self.assertTrue(np.isfinite(reward))
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsInstance(info, dict)


if __name__ == "__main__":
    unittest.main()
