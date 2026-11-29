import tempfile
from pathlib import Path
import unittest

from gymnasium.utils.env_checker import check_env
import numpy as np
import torch

from benchmark import ALGORITHMS, Cart, DT, F_MAX, X_MAX, episode, latency, make_model


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gym_contract(self):
        check_env(Cart(), skip_render_check=True)

    def test_repeatable_and_separate_reset(self):
        a,b,c = Cart(), Cart(), Cart("stress")
        x, ix = a.reset(seed=100_007)
        y, iy = b.reset(seed=100_007)
        _, iz = c.reset(seed=200_007)
        np.testing.assert_array_equal(x,y)
        self.assertEqual(ix,iy)
        self.assertLess(abs(ix["initial_theta_rad"]),0.65)
        self.assertGreater(abs(iz["initial_theta_rad"]),0.75)

    def test_period_and_clipping(self):
        e = Cart()
        e.reset(seed=1)
        _,_,_,_,info = e.step(np.array([2.0]))
        self.assertAlmostEqual(e.data.time,DT)
        self.assertEqual(info["force_n"],F_MAX)

    def test_rail_is_terminal_not_timeout(self):
        e = Cart(horizon=1)
        e.reset(seed=1)
        e.data.qpos[0] = X_MAX + 0.01
        _,_,term,trunc,info = e.step(np.zeros(1))
        self.assertTrue(term and not trunc and info["rail_exit"])

    def test_timeout_is_not_a_fall(self):
        e = Cart(horizon=1)
        e.reset(seed=1)
        _,_,term,trunc,info = e.step(np.zeros(1))
        self.assertTrue(trunc and not term and not info["rail_exit"])

    def test_effort_denominator(self):
        row = episode(Cart(horizon=4), lambda _: np.array([0.1]), 100_000)
        self.assertEqual(row["steps"],4)
        self.assertAlmostEqual(row["force_rms_n"],1.5)
        self.assertAlmostEqual(row["force_total_variation_n"],1.5)

    def test_latency_returns_exact_sample_count(self):
        out = latency({"a":lambda _ : np.zeros(1),"b":lambda _:np.ones(1)},103)
        self.assertEqual(set(out),{"a","b"})
        self.assertTrue(all(len(v)==103 and min(v)>0 for v in out.values()))

    def test_exact_budget_and_checkpoint_round_trip(self):
        for name, cls in ALGORITHMS.items():
            model = make_model(name,Cart(),11,512)
            model.learn(total_timesteps=512)
            self.assertEqual(model.num_timesteps,512)
            self.assertGreater(model._n_updates,0)
            obs,_ = Cart().reset(seed=100_000)
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)/name
                model.save(dest)
                loaded = cls.load(dest,device="cpu")
                np.testing.assert_allclose(model.predict(obs,deterministic=True)[0],
                                           loaded.predict(obs,deterministic=True)[0])

    def test_reject_unequal_rollout_budget(self):
        with self.assertRaises(ValueError):
            make_model("PPO",Cart(),11,513)


if __name__ == "__main__":
    unittest.main()
