import unittest

import numpy as np

from escolher_controlador import escolher, exemplos
from modelo_residual import aprender, custo_real, erro, mpc
from pid_lqr import A, B, PID, U_MAX, lqr, simular
from simuladores import cpu, recomendar


class TestExtras(unittest.TestCase):
    def test_mujoco_cpu(self):
        t, x, v = cpu()
        np.testing.assert_allclose([t, x, v], [.5, .1275, .5], atol=1e-8)

    def test_distincao_backends(self):
        self.assertIn("CPU", recomendar(False, False, True))
        self.assertIn("Warp", recomendar(False, True, True))
        self.assertIn("Isaac", recomendar(True, True, True))

    def test_pid_lqr_estabilizam_no_exemplo(self):
        gain = lqr(A, B)
        self.assertLess(max(abs(np.linalg.eigvals(A - B @ gain))), 1.)
        for policy in (PID().agir, lambda x: -(gain @ x).item()):
            states, inputs = simular(policy)
            self.assertLess(abs(states[-1, 0]), .05)
            self.assertLessEqual(abs(inputs).max(), U_MAX)

    def test_escolha_e_contexto(self):
        servo, carrinho, inspecao = exemplos()
        self.assertIn("PID", escolher(servo)[0])
        self.assertIn("LQR", escolher(carrinho)[0])
        self.assertTrue(escolher(inspecao)[1])

    def test_residual_holdout_e_mpc_finito(self):
        fit = aprender()
        self.assertLess(erro(*fit), 1e-10)
        self.assertGreater(erro(A, B), .01)
        self.assertTrue(np.isfinite(custo_real(mpc(*fit), steps=10)))


if __name__ == "__main__":
    unittest.main()
