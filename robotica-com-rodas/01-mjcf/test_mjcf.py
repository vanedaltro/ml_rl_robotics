import unittest

import mujoco
import numpy as np

from demo import simulate
from wheel_biped import ACTION_SCALE, CONTROL_DT, SUBSTEPS, action_to_ctrl, apply_action, load_model, reset_model


class TestMJCF(unittest.TestCase):
    def setUp(self):
        self.model = load_model()
        self.data = mujoco.MjData(self.model)

    def test_model_contract(self):
        self.assertEqual((self.model.nq, self.model.nv, self.model.nu), (13, 12, 6))
        self.assertAlmostEqual(self.model.opt.timestep * SUBSTEPS, CONTROL_DT)
        np.testing.assert_allclose(self.model.actuator_ctrlrange[:, 1], ACTION_SCALE)
        reset_model(self.model, self.data)
        np.testing.assert_allclose(self.data.qpos[3:7], [1, 0, 0, 0])
        apply_action(self.model, self.data, np.zeros(6))
        self.assertAlmostEqual(self.data.time, CONTROL_DT)

    def test_action_clipping_and_validation(self):
        np.testing.assert_allclose(action_to_ctrl(np.ones(6) * 4), ACTION_SCALE)
        with self.assertRaises(ValueError):
            action_to_ctrl([0, np.nan, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            action_to_ctrl([0, 0])

    def test_reference_controller_balances_this_setup(self):
        baseline = simulate(self.model, 0.06, 250, "zero")
        reference = simulate(self.model, 0.06, 250, "pd")
        self.assertTrue(baseline["queda"])
        self.assertFalse(reference["queda"])
        self.assertLess(abs(reference["inclinacao_final_rad"]), 0.01)
