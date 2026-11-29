import unittest

import mujoco
import numpy as np

from demo import run
from lqr_sagital import SagittalLQR
from wheel_biped import load_model, observe, pitch_from_gravity, reset_model


class TestEquilibrio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()
        cls.lqr = SagittalLQR(cls.model)

    def test_sensor_sign(self):
        data = mujoco.MjData(self.model)
        for angle in (-0.18, 0, 0.18):
            reset_model(self.model, data, angle)
            obs = observe(self.model, data, (0, 0), np.zeros(6))
            self.assertEqual(obs.shape, (24,))
            self.assertAlmostEqual(pitch_from_gravity(obs[:3]), angle, places=6)

    def test_reduced_linear_closed_loop_stable(self):
        a, b, k = self.lqr.a, self.lqr.b, self.lqr.k
        self.assertEqual((a.shape, b.shape, k.shape), ((4, 4), (4, 1), (1, 4)))
        self.assertLess(max(abs(np.linalg.eigvals(a - b @ k))), 1)

    def test_lqr_survives_small_perturbation(self):
        result = run(self.model, self.lqr.act, 0.06, 250, 0)
        self.assertFalse(result["queda"])
        self.assertLess(abs(result["inclinacao_final_rad"]), 0.03)

    def test_delay_not_applied_immediately(self):
        calls = []
        result = run(self.model, lambda _: calls.append(1) or np.ones(6), 0.06, 1, 1)
        self.assertEqual(calls, [1])
        self.assertEqual(result["integral_acao_normalizada_ao_quadrado"], 0)
