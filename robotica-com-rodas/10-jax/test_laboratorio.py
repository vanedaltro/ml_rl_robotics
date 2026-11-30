"""Execute com python -m unittest -v, a partir do diretório do capítulo."""
import importlib.util
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import laboratorio as lab


class JaxTests(unittest.TestCase):
    def test_gradiente_e_regressao(self):
        w, gradientes = lab.regressao_ml()
        np.testing.assert_allclose(gradientes, [-24, -6, 0, -6, -24])
        self.assertAlmostEqual(float(w), 3, places=5)

    def test_oscilador_contra_solucao_exata(self):
        omega = 1.7
        t = jnp.arange(161) * 0.025
        exato = jnp.stack((jnp.cos(omega*t), -omega*jnp.sin(omega*t)), axis=1)
        np.testing.assert_allclose(lab.oscilador(omega), exato, atol=5e-6, rtol=0)

    def test_rk4_converge_ao_refinar_passo(self):
        def erro(dt, passos):
            return abs(float(lab.oscilador(1.7, dt, passos)[-1, 0] - jnp.cos(6.8)))

        self.assertLess(erro(0.1, 40), erro(0.2, 20) / 10)

    def test_recupera_frequencia(self):
        dados = jnp.cos(1.7 * jnp.arange(161) * 0.025)
        omega, perdas = lab.ajusta_omega(dados)
        self.assertAlmostEqual(float(omega), 1.7, places=4)
        self.assertLess(float(perdas[-1]), float(perdas[0]) / 1000)

    def test_lote_igual_a_trajetorias_individuais(self):
        iniciais = jnp.array([[0., 0., 0.1, 0.], [0., 0., -0.1, 0.]])
        pesos = jnp.array([0., 0., 0.7, 0.18])
        estados, forcas = lab.carrinhos_em_lote(iniciais, pesos)
        self.assertEqual(estados.shape, (2, 49, 4))
        self.assertEqual(forcas.shape, (2, 48))
        for i, s in enumerate(iniciais):
            estado_ref, forca_ref = lab.trajetoria_carrinho(s, pesos)
            np.testing.assert_allclose(estados[i], estado_ref, atol=1e-6)
            np.testing.assert_allclose(forcas[i], forca_ref, atol=1e-6)
        np.testing.assert_allclose(estados[0], -estados[1], atol=1e-6)

    def test_gradiente_trajetoria_contra_diferenca_finita(self):
        iniciais = jnp.array([[0., 0., 0.12, 0.], [0., 0., -0.08, 0.]])
        w = jnp.array([0., 0., 0.7, 0.18])
        g = jax.grad(lab.custo_carrinho)(w, iniciais)
        delta = 1e-3 * jnp.eye(4)
        manual = jax.vmap(lambda d: (
            lab.custo_carrinho(w + d, iniciais) - lab.custo_carrinho(w - d, iniciais)
        ) / (2e-3))(delta)
        np.testing.assert_allclose(g, manual, atol=2e-4, rtol=0.02)

    def test_ajuste_de_politica_reduz_custo_nos_estados_de_treino(self):
        iniciais = jnp.zeros((8, 4)).at[:, 2].set(jnp.linspace(-0.12, 0.12, 8))
        w = jnp.array([0., 0., 0.7, 0.18])
        ajustados = lab.otimiza_politica(w, iniciais)
        self.assertLess(float(lab.custo_carrinho(ajustados, iniciais)),
                        float(lab.custo_carrinho(w, iniciais)))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch opcional")
    def test_paridade_torch(self):
        from comparacao_torch import regressao_ml
        w_torch, g_torch = regressao_ml()
        w_jax, g_jax = lab.regressao_ml()
        np.testing.assert_allclose(w_jax, w_torch.numpy(), atol=1e-6)
        np.testing.assert_allclose(g_jax, g_torch.numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
