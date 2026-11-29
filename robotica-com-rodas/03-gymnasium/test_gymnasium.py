import unittest
import warnings

import numpy as np
from gymnasium.utils.env_checker import check_env

from demo import example
from wheel_env import WheelBipedEnv, make_env


class TestGymnasium(unittest.TestCase):
    def test_contract_checker(self):
        env = WheelBipedEnv()
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".* A Box observation space .*infinity.*")
                check_env(env, skip_render_check=True)
        finally:
            env.close()

    def test_seed_and_observation_layout(self):
        env = make_env()
        try:
            o1, _ = env.reset(seed=42)
            o2, _ = env.reset(seed=42)
            np.testing.assert_array_equal(o1, o2)
            np.testing.assert_array_equal(o2[18:], np.zeros(6))
            action = np.zeros(6, dtype=np.float32)
            action[0] = 0.15
            obs, reward, terminal, truncated, info = env.step(action)
            np.testing.assert_allclose(obs[18:], action)
            self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
            self.assertFalse(terminal or truncated)
            self.assertAlmostEqual(info["time_s"], 0.02)
        finally:
            env.close()

    def test_terminal_not_truncation(self):
        end = example(0.25, 100)
        self.assertTrue(end["terminated"])
        self.assertFalse(end["truncated"])
        self.assertEqual(end["termos_ultimo_passo"]["queda"], -10.0)

    def test_truncation_not_terminal(self):
        end = example(0, 5)
        self.assertFalse(end["terminated"])
        self.assertTrue(end["truncated"])
        self.assertEqual(end["passos"], 5)

    def test_invalid_action(self):
        env = make_env()
        try:
            env.reset(seed=42)
            with self.assertRaises(ValueError):
                env.step([2] * 6)
        finally:
            env.close()
