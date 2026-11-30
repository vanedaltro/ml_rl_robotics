import unittest

import numpy as np
import torch

from laboratorio import (DT, Controlador, Estimador, condicao, diferenca,
                         episodio, gerar_treino, ganho_lqr, novo, sensor)


class TesteSensores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.m, cls.d = novo()
        cls.k = ganho_lqr(cls.m)[0].ravel()

    def test_delta_abertura_angulo(self):
        v = diferenca(np.array([.02, -np.pi+.001]), np.array([0., np.pi-.001]))
        np.testing.assert_allclose(v, [.02/DT, .002/DT])

    def test_observacao_nao_vaza_velocidades(self):
        rng = np.random.default_rng(123)
        np.testing.assert_allclose(sensor(np.array([.2, .3, 20., -13.]), rng, 0.),
                                   sensor(np.array([.2, .3, -20., 13.]), rng, 0.))

    def test_completo_e_sem_memoria(self):
        s = np.array([.1, .2, .3, .4])
        c = Controlador("completo", self.k)
        c0 = Controlador("uma_leitura", self.k)
        np.testing.assert_equal(c.estimar(s), s)
        np.testing.assert_equal(c0.estimar(s[:2]), [.1, .2, 0., 0.])

    def test_diferenca_reset(self):
        c = Controlador("duas_leituras", self.k)
        np.testing.assert_equal(c.estimar(np.array([1., .3]))[2:], [0., 0.])
        np.testing.assert_allclose(c.estimar(np.array([1.01, .28]))[2:], [1., -2.])
        c.reiniciar()
        np.testing.assert_equal(c.estimar(np.array([0., 0.]))[2:], [0., 0.])

    def test_gru_reset_e_sequencia_causal(self):
        torch.manual_seed(11)
        g = Estimador().eval()
        x = torch.randn(1, 7, 4)
        with torch.inference_mode():
            a, _ = g(x)
            h = None
            prefix = []
            for t in range(x.shape[1]):
                y, h = g(x[:,t:t+1], h)
                prefix.append(y)
            torch.testing.assert_close(a, torch.cat(prefix, dim=1))
        c = Controlador("gru", self.k, g)
        c.estimar(np.array([0., .1]))
        self.assertIsNotNone(c.h)
        c.reiniciar()
        self.assertIsNone(c.h)
        self.assertIsNone(c.anterior)

    def test_treino_alvos_separados(self):
        x, y = gerar_treino(self.m, self.d, self.k, 1, n=3, passos=8)
        self.assertEqual(x.shape, (3, 8, 4))
        self.assertEqual(y.shape, (3, 8, 2))
        torch.testing.assert_close(x[:,0,2:], torch.zeros(3,2))
        torch.testing.assert_close(y[:,0], torch.zeros(3,2))

    def test_seeds_pareadas_e_controle_positivo(self):
        r, t = episodio(self.m, self.d, Controlador("completo", self.k), 100_002, 0., False)
        r0, _ = episodio(self.m, self.d, Controlador("uma_leitura", self.k), 100_002, 0., False)
        th, x = condicao(100_002, False)
        self.assertEqual((r["theta0_rad"],r["x0_m"]), (th,x))
        self.assertEqual((r0["theta0_rad"],r0["x0_m"]), (th,x))
        self.assertTrue(r["estabilizou"])
        self.assertFalse(r["saiu_trilho"])
        self.assertEqual(len(t), r["passos"])


if __name__ == "__main__":
    unittest.main()
