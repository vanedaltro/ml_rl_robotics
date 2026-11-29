import unittest

import numpy as np
import torch

from ppo import ActorCritic, avaliar, clipped_surrogate, coletar, gae, montar, otimizar


class TestPPO(unittest.TestCase):
    def test_terminado_truncado_e_reset(self):
        r = torch.ones(2, 2)
        v = torch.zeros_like(r)
        nxt = torch.full_like(r, 5)
        term = torch.tensor([[True, False], [False, False]])
        trunc = torch.tensor([[False, True], [False, False]])
        adv, ret = gae(r, v, nxt, term, trunc, gamma=0.9, lam=1)
        torch.testing.assert_close(adv, torch.tensor([[1.0, 5.5], [5.5, 5.5]]))
        torch.testing.assert_close(adv, ret)

    def test_gae_propaga_em_episodio_aberto(self):
        r = torch.ones(2, 1)
        v = torch.zeros_like(r)
        end = torch.zeros_like(r, dtype=torch.bool)
        a, _ = gae(r, v, v, end, end, gamma=0.8, lam=0.5)
        torch.testing.assert_close(a.flatten(), torch.tensor([1.4, 1.0]))

    def test_clip_dois_sinais(self):
        ratio = torch.tensor([1.4, 0.6, 0.6, 1.4])
        adv = torch.tensor([1.0, -1.0, 1.0, -1.0])
        torch.testing.assert_close(clipped_surrogate(ratio, adv), torch.tensor([1.2, -0.8, 0.6, -1.4]))

    def test_gaussiana_com_limites_e_logdensidade_finita(self):
        model = ActorCritic(4, np.array([-3], np.float32), np.array([3], np.float32))
        z = torch.tensor([[-60.0], [60.0]])
        a = model.action(z)
        torch.testing.assert_close(a, torch.tensor([[-3.0], [3.0]]))
        self.assertTrue(torch.isfinite(model.log_prob(model.dist(torch.zeros(2, 4)), z)).all())

    def test_coleta_e_passo_de_otimizacao_chamam_ambiente(self):
        torch.manual_seed(42)
        env = montar("InvertedPendulum-v5", 4)
        try:
            state, _ = env.reset(seed=42)
            a = ActorCritic(4, env.action_space.low, env.action_space.high)
            _, b = coletar([env], [state], a, 16)
            opt = torch.optim.Adam(a.parameters(), lr=3e-4)
            antes = a.actor[0].weight.detach().clone()
            logs = otimizar(a, opt, b, epochs=1)
            self.assertTrue(all(np.isfinite(v) for v in logs.values()))
            self.assertFalse(torch.equal(a.actor[0].weight, antes))
            r = avaliar("InvertedPendulum-v5", 4, a, [100042])
            self.assertLessEqual(r["duracao"], 4)
            self.assertGreater(r["duracao"], 0)
            self.assertGreaterEqual(r["terminais"] + r["truncados"], 1)
        finally:
            env.close()

    def test_bipede_aceita_lote_ppo_de_seis_acoes(self):
        torch.manual_seed(42)
        env = montar("WheelBiped-v0", 10)
        try:
            state, _ = env.reset(seed=42)
            a = ActorCritic(24, env.action_space.low, env.action_space.high)
            _, b = coletar([env], [state], a, 4)
            self.assertEqual(tuple(b[0].shape), (4, 24))
            self.assertEqual(tuple(b[1].shape), (4, 6))
            self.assertTrue(all(torch.isfinite(t).all() for t in b))
        finally:
            env.close()
