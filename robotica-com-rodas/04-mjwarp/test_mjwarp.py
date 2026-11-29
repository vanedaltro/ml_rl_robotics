import unittest
import mujoco
import numpy as np
from bench import carregar, controles, cpu


class TestBancada(unittest.TestCase):
    def test_o_estado_e_por_mundo(self):
        m, _ = carregar()
        ctrl = np.array([[-0.4], [0.0], [0.2], [0.2]])
        lote, trace = cpu(m, ctrl, 40)
        self.assertEqual(trace.shape, (40, 4, 2))
        np.testing.assert_allclose(trace[:, 2], trace[:, 3])
        np.testing.assert_equal(trace[:, 1], 0)
        self.assertLess(lote[0].qpos[0], 0)
        self.assertGreater(lote[2].qpos[0], 0)
        self.assertAlmostEqual(lote[3].time, 40 * m.opt.timestep)

    def test_reset_independente(self):
        m, _ = carregar()
        lote, _ = cpu(m, controles(m, 4), 27)
        old = lote[2].qpos.copy()
        mujoco.mj_resetData(m, lote[0])
        np.testing.assert_equal(lote[0].qpos, m.qpos0)
        np.testing.assert_equal(lote[2].qpos, old)
        self.assertEqual(lote[0].time, 0)
        self.assertGreater(lote[2].time, 0)
