import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cnn import (backward, comparar, conv2d, conv2d_backward, cross_entropy,
                 diferencas_finitas, exemplo, forward, pool, pool_backward)


class TestCNN(unittest.TestCase):
    def test_convolucao_simples(self):
        x = np.arange(1., 10.).reshape(1, 1, 3, 3)
        w = np.array([[[[1., 0.], [0., -1.]]]])
        np.testing.assert_array_equal(conv2d(x, w, np.zeros(1)),
                                      np.full((1, 1, 2, 2), -4.))

    def test_convolucao_backward_soma_janelas(self):
        x = np.arange(1., 10.).reshape(1, 1, 3, 3)
        w = np.ones((1, 1, 2, 2))
        dx, dw, db = conv2d_backward(np.ones((1, 1, 2, 2)), x, w)
        np.testing.assert_array_equal(dx[0, 0], [[1, 2, 1], [2, 4, 2], [1, 2, 1]])
        np.testing.assert_array_equal(dw[0, 0], [[12, 16], [24, 28]])
        np.testing.assert_array_equal(db, [4])

    def test_maxpool_empate(self):
        x = np.array([[[[7., 7.], [3., 2.]]]])
        y, ix = pool(x)
        dx = pool_backward(y, ix, x.shape)
        np.testing.assert_array_equal(dx[0, 0], [[7, 0], [0, 0]])

    def test_maxpool_sobreposto(self):
        x = np.zeros((1, 1, 3, 3))
        x[0, 0, 1, 1] = 9
        y, ix = pool(x, stride=1)
        dx = pool_backward(np.ones_like(y), ix, x.shape, stride=1)
        esperado = np.zeros_like(x)
        esperado[0, 0, 1, 1] = 4
        np.testing.assert_array_equal(dx, esperado)

    def test_loss_estavel_para_logits_grandes(self):
        loss, grad = cross_entropy(np.array([[1000., 1000.], [-1000., -1000.]]),
                                   np.array([0, 1]))
        self.assertAlmostEqual(loss, np.log(2))
        np.testing.assert_array_equal(grad, [[-.25, .25], [.25, -.25]])

    def test_gradiente_relu_zero_e_kink_nao_passam_por_erro(self):
        t, y = exemplo()
        loss, cache, _ = forward(t, y)
        t["b_conv"][0] -= cache[0][0, 0, 0, 0]
        _, skipped = diferencas_finitas(t, y, 1e-5)
        self.assertGreater(skipped["b_conv"], 0)
        self.assertTrue(np.isfinite(loss))

    def test_todos_os_gradientes_por_diferencas_finitas(self):
        r = comparar(numpy_only=True)
        self.assertEqual(sum(x["checados_por_diferencas_finitas"]
                             for x in r["gradientes"].values()), 209)
        self.assertLess(max(x["erro_max_diferencas_finitas"]
                            for x in r["gradientes"].values()), 1e-8)
        self.assertLess(r["sgd_um_passo_mesmo_lote"]["loss_depois"], r["loss_numpy"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch não instalado")
    def test_todos_os_gradientes_pytorch(self):
        r = comparar()
        self.assertLess(max(x["erro_max_pytorch"] for x in r["gradientes"].values()), 1e-12)
        self.assertLess(r["erro_logits_pytorch"], 1e-12)

    def test_cli_escreve_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "dados.json"
            entrada = Path(__file__).with_name("cnn.py")
            cp = subprocess.run([sys.executable, str(entrada), "--numpy-only",
                                 "--saida", str(out)], capture_output=True,
                                text=True, check=True)
            self.assertEqual(json.loads(cp.stdout), json.loads(out.read_text()))


if __name__ == "__main__":
    unittest.main()
