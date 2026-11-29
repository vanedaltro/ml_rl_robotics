import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import mujoco
import numpy as np
import torch

from comum import DT, F_MAX, aplicar, novo, reiniciar, simular
from comparar import ComAtraso
from lqr import LQR
from mpc import MPC
from pid import GANHOS, PID
from ppo import Carrinhos, PPO, treinar


class Constante:
    nome = "constante"

    def __init__(self, u):
        self.u = u

    def reiniciar(self):
        pass

    def agir(self, m, d):
        return self.u


class TestCarrinho(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_subpassos_saturacao_e_keyframe_em_radianos(self):
        m, d = novo()
        aplicar(m, d, 2 * F_MAX)
        self.assertAlmostEqual(d.time, DT, places=12)
        self.assertEqual(d.ctrl[0], F_MAX)
        mujoco.mj_resetDataKeyframe(m, d, m.key("pendurado").id)
        self.assertAlmostEqual(d.qpos[1], np.pi)

    def test_perturbacao_massa_inercia_sem_mudar_modelo_nominal(self):
        m, _ = novo()
        pesado, _ = novo(1.5)
        i = m.body("haste").id
        self.assertAlmostEqual(pesado.body_mass[i], 1.5 * m.body_mass[i])
        np.testing.assert_allclose(pesado.body_inertia[i], 1.5 * m.body_inertia[i])
        self.assertAlmostEqual(m.body_mass[i], 0.2)

    def test_demanda_janela_e_estado_posterior(self):
        zero = Constante(0.0)
        r = simular(zero, 0.0, segundos=1.0)
        self.assertTrue(r["ok"])
        self.assertEqual(len(r["traj"]), 100)
        m, d = novo()
        r = simular(Constante(1.0), 0.0, segundos=1.0, m=m, d=d)
        self.assertGreater(r["traj"][0, 0], 0)
        self.assertAlmostEqual(r["traj"][-1, 0], d.qpos[0])
        r = simular(zero, 0.0, segundos=1.0, x0=1.96)
        self.assertFalse(r["ok"])
        self.assertEqual(len(r["traj"]), 0)
        self.assertIsNone(r["t_acom"])
        with self.assertRaises(ValueError):
            simular(zero, 0.0, segundos=0.5)

    def test_fila_atraso_e_reset(self):
        atraso = ComAtraso(Constante(4), 2)
        atraso.reiniciar()
        self.assertEqual([atraso.agir(None, None) for _ in range(4)], [0, 0, 4, 4])
        atraso.reiniciar()
        self.assertEqual(atraso.agir(None, None), 0)

    def test_lqr_polos_estaveis_e_controle_local(self):
        m, d = novo()
        lqr = LQR(m)
        self.assertLess(max(abs(np.linalg.eigvals(lqr.A - lqr.B @ lqr.K))), 1.0)
        for controlador in [PID(**GANHOS), lqr]:
            self.assertTrue(simular(controlador, np.radians(10), m=m, d=d)["ok"])

    def test_mpc_seed_independente_da_ordem_dos_ensaios(self):
        m, d = novo()
        c = MPC(m, amostras=8, horizonte=5, seed=3)
        reiniciar(m, d, 0.1)
        u = c.agir(m, d)
        c.agir(m, d)
        c.reiniciar()
        self.assertEqual(u, c.agir(m, d))
        self.assertLessEqual(abs(u), F_MAX)

    def test_ppo_truncamento_devolve_observacao_final_antes_do_reset(self):
        c = Carrinhos(n=3, passos_max=1, seed=7)
        depois, recompensa, terminal, corte, final = c.passo(np.zeros(3))
        self.assertEqual(final.shape, (3, 5))
        self.assertTrue(np.isfinite(recompensa).all())
        self.assertFalse(terminal.any())
        self.assertTrue(corte.all())
        self.assertFalse(np.allclose(depois, final))

    def test_ppo_checkpoint_e_swingup_fornecido(self):
        m, d = novo()
        rede = PPO()
        self.assertTrue(simular(rede, np.pi, segundos=8, m=m, d=d)["ok"])

    def test_um_lote_ppo_reproduzivel(self):
        with TemporaryDirectory() as tmp:
            torch.set_num_threads(1)
            rede1 = treinar(passos_total=8, n=2, T=4, epocas=1, minibatches=2,
                            seed=11, saida=Path(tmp) / "a.pt")
            rede2 = treinar(passos_total=8, n=2, T=4, epocas=1, minibatches=2,
                            seed=11, saida=Path(tmp) / "b.pt")
            for a, b in zip(rede1.parameters(), rede2.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            PPO(Path(tmp) / "a.pt")


if __name__ == "__main__":
    unittest.main()
