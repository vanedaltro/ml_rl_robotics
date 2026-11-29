"""MPC não linear por amostragem (MPPI), usando o próprio MuJoCo como modelo de previsão.

A cada decisão (10 ms): sorteia N sequências de força para os próximos H passos, simula todas com
mujoco.rollout, dá um custo a cada uma e faz uma média ponderada (as melhores pesam mais).
Aplica só a primeira força e, na próxima decisão, recomeça deslocando o plano.
"""
import mujoco
import numpy as np
from mujoco import rollout

from comum import F_MAX, SUBPASSOS, angulo


class MPC:
    nome = "MPC"

    def __init__(self, m, amostras=256, horizonte=60, sigma=6.0, lam=1.0, fios=2, seed=0):
        if amostras < 2 or horizonte < 2 or fios < 1 or sigma <= 0 or lam <= 0:
            raise ValueError("Parâmetros inválidos de MPC")
        self.N, self.H, self.sigma, self.lam = amostras, horizonte, sigma, lam
        self.modelo = m                                 # o mesmo modelo para todas as amostras
        self.dados = [mujoco.MjData(m) for _ in range(fios)]  # um MjData por fio de execução
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.seed = seed
        self.reiniciar()

    def reiniciar(self):
        self.plano = np.zeros(self.H)
        self.rng = np.random.default_rng(self.seed)

    def custo(self, estados, forcas):
        # estados: (N, H*SUBPASSOS, 5) = [tempo, x, theta, x_vel, theta_vel]; pega um a cada decisão
        s = estados[:, SUBPASSOS - 1::SUBPASSOS, :]
        x, th, xv, thv = s[..., 1], angulo(s[..., 2]), s[..., 3], s[..., 4]
        c = 20 * (1 - np.cos(th)) + 4.0 * x ** 2 + 0.5 * xv ** 2 + 0.05 * thv ** 2 + 1e-3 * forcas ** 2
        c += 1000.0 * (np.abs(x) > 1.8)                    # longe dos batentes
        c[:, -1] *= 10                                     # custo final pesa mais
        return c.sum(axis=1)

    def agir(self, m, d):
        estado0 = np.zeros(mujoco.mj_stateSize(m, self.spec))
        mujoco.mj_getState(m, d, estado0, self.spec)
        ruido = self.rng.normal(0, self.sigma, (self.N, self.H))
        ruido[0] = 0                                        # uma amostra é o próprio plano
        forcas = np.clip(self.plano + ruido, -F_MAX, F_MAX)
        ctrl = np.repeat(forcas, SUBPASSOS, axis=1)[..., None]          # (N, H*SUBPASSOS, 1)
        estados, _ = rollout.rollout(self.modelo, self.dados, np.tile(estado0, (self.N, 1)), ctrl,
                                     persistent_pool=True)
        J = self.custo(estados, forcas)
        w = np.exp(-(J - J.min()) / self.lam)
        w /= w.sum()
        self.plano = w @ forcas                              # média ponderada das sequências
        u = self.plano[0]
        self.plano = np.roll(self.plano, -1)                 # desloca para a próxima decisão
        self.plano[-1] = self.plano[-2]
        return float(u)
