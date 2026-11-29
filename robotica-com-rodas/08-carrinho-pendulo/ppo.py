"""PPO para o carrinho-pêndulo: N carrinhos em paralelo com mujoco.rollout (laço em C, sem GPU).

    python ppo.py                 # treina (~2 M passos, alguns minutos na CPU) e salva ppo_retreinado.pt

A política vê [x, sen θ, cos θ, vel x, vel θ] e devolve uma força em [-1, 1] x 15 N.
Começa em ângulos sorteados de -180 a 180 graus: aprende a subir o pêndulo e a equilibrá-lo.
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
from mujoco import rollout

from comum import F_MAX, SUBPASSOS, X_MAX, angulo, estado, novo


def observar(s):
    """s: (..., 4) = [x, theta, x_vel, theta_vel] -> (..., 5) escalado para a rede."""
    x, th, xv, thv = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    return np.stack([x / 2, np.sin(th), np.cos(th), xv / 3, thv / 8], axis=-1).astype(np.float32)


class Carrinhos:
    """N ambientes em lote. Estado completo do MuJoCo: [tempo, x, theta, x_vel, theta_vel]."""

    def __init__(self, n=64, passos_max=500, fios=2, seed=0):
        self.m, _ = novo()
        self.n, self.passos_max = n, passos_max
        self.dados = [mujoco.MjData(self.m) for _ in range(fios)]
        self.rng = np.random.default_rng(seed)
        self.s = np.zeros((n, 5))
        self.t = np.zeros(n, dtype=int)
        self.reiniciar(np.ones(n, bool))

    def reiniciar(self, quais):
        k = int(quais.sum())
        self.s[quais] = 0
        self.s[quais, 1] = self.rng.uniform(-0.5, 0.5, k)          # x
        self.s[quais, 2] = self.rng.uniform(-np.pi, np.pi, k)       # theta
        self.t[quais] = 0

    def obs(self):
        return observar(np.column_stack([self.s[:, 1], angulo(self.s[:, 2]), self.s[:, 3], self.s[:, 4]]))

    def passo(self, acao):
        u = np.clip(acao, -1, 1) * F_MAX
        ctrl = np.repeat(u[:, None, None], SUBPASSOS, axis=1)
        est, _ = rollout.rollout(self.m, self.dados, self.s, ctrl, persistent_pool=True)
        self.s = est[:, -1, :].copy()
        self.t += 1
        x, th, thv = self.s[:, 1], angulo(self.s[:, 2]), self.s[:, 4]
        r = (1 + np.cos(th)) / 2 - 0.1 * x ** 2 - 0.01 * thv ** 2 * (np.cos(th) > 0.9) - 1e-3 * np.clip(acao, -1, 1) ** 2
        bateu = np.abs(x) > X_MAX
        r = r - 10.0 * bateu
        cortado = (self.t >= self.passos_max) & ~bateu
        fim = bateu | cortado
        obs_final = self.obs()                                        # antes do reset (para o bootstrap)
        self.reiniciar(fim)
        return self.obs(), r.astype(np.float32), bateu, cortado, obs_final


def mlp(a, b, h=(64, 64)):
    camadas, n = [], a
    for k in h:
        camadas += [nn.Linear(n, k), nn.Tanh()]
        n = k
    camadas.append(nn.Linear(n, b))
    return nn.Sequential(*camadas)


class AtorCritico(nn.Module):
    def __init__(self, nobs=5, nacao=1):
        super().__init__()
        self.ator, self.critico = mlp(nobs, nacao), mlp(nobs, 1)
        self.log_std = nn.Parameter(torch.full((nacao,), np.log(0.5)))
        with torch.no_grad():                       # ator começa quase neutro (lição do Ep. 5)
            self.ator[-1].weight.mul_(0.01)
            self.ator[-1].bias.zero_()

    def dist(self, o):
        return torch.distributions.Normal(self.ator(o), self.log_std.exp())


def treinar(passos_total=2_000_000, n=64, T=64, epocas=5, minibatches=4, gamma=0.99, lam=0.95,
            clip=0.2, lr=3e-4, ent=0.0, seed=0, saida="ppo_carrinho.pt"):
    if passos_total < n * T or min(n, T, epocas, minibatches) < 1 or minibatches > n * T:
        raise ValueError("O orçamento deve cobrir ao menos um lote n*T e os minimlotes devem caber nele")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env, rede = Carrinhos(n, seed=seed), AtorCritico()
    opt = torch.optim.Adam(rede.parameters(), lr=lr)
    o = torch.as_tensor(env.obs())
    ret_ep, hist, t0 = np.zeros(n), [], time.time()
    iters = passos_total // (n * T)
    for it in range(iters):
        O, A, LP, R, V, TERM, FIM, VF = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(T):
                dist = rede.dist(o)
                a = dist.sample()
                o2, r, bateu, cortado, of = env.passo(a.numpy()[:, 0])
                O.append(o); A.append(a); LP.append(dist.log_prob(a).sum(-1)); R.append(torch.as_tensor(r))
                V.append(rede.critico(o)[:, 0])
                TERM.append(torch.as_tensor(bateu, dtype=torch.float32))
                FIM.append(torch.as_tensor(bateu | cortado, dtype=torch.float32))
                VF.append(rede.critico(torch.as_tensor(of))[:, 0])     # valor do estado final (bootstrap)
                ret_ep += r
                for i in np.where(bateu | cortado)[0]:
                    hist.append(ret_ep[i]); ret_ep[i] = 0
                o = torch.as_tensor(o2)
            v_ult = rede.critico(o)[:, 0]
            adv, ultimo = torch.zeros(T, n), torch.zeros(n)
            for k in reversed(range(T)):
                v_prox = v_ult if k == T - 1 else V[k + 1]
                # quem terminou de verdade: futuro 0; quem foi cortado: futuro = V(estado final)
                v_prox = torch.where(FIM[k] > 0, VF[k] * (1 - TERM[k]), v_prox)
                delta = R[k] + gamma * v_prox - V[k]
                ultimo = delta + gamma * lam * (1 - FIM[k]) * ultimo
                adv[k] = ultimo
            ret = adv + torch.stack(V)
        O, A, LP, adv, ret = torch.cat(O), torch.cat(A), torch.cat(LP), adv.flatten(), ret.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = np.arange(len(O))
        for _ in range(epocas):
            rng.shuffle(idx)
            for mb in np.array_split(idx, minibatches):
                dist = rede.dist(O[mb])
                razao = torch.exp(dist.log_prob(A[mb]).sum(-1) - LP[mb])
                p1, p2 = razao * adv[mb], torch.clamp(razao, 1 - clip, 1 + clip) * adv[mb]
                perda = -torch.min(p1, p2).mean() + 0.5 * ((rede.critico(O[mb])[:, 0] - ret[mb]) ** 2).mean() \
                    - ent * dist.entropy().mean()
                opt.zero_grad(); perda.backward(); nn.utils.clip_grad_norm_(rede.parameters(), 0.5); opt.step()
        if it % 20 == 0 or it == iters - 1:
            media = np.mean(hist[-100:]) if hist else 0.0
            print(f"it {it:4d}  passos {(it + 1) * n * T / 1e6:5.2f} M  retorno {media:7.1f}  "
                  f"std {rede.log_std.exp().item():.2f}  {time.time() - t0:5.0f} s", flush=True)
    torch.save(rede.state_dict(), saida)
    return rede


class PPO:
    """A política treinada como controlador (média da gaussiana, sem ruído)."""
    nome = "PPO"

    def __init__(self, caminho=Path(__file__).with_name("ppo_carrinho.pt")):
        self.rede = AtorCritico()
        self.rede.load_state_dict(torch.load(caminho, map_location="cpu", weights_only=True))
        self.rede.eval()

    def reiniciar(self):
        pass

    def agir(self, m, d):
        with torch.no_grad():
            a = self.rede.ator(torch.as_tensor(observar(estado(d))[None]))[0, 0].item()
        return float(np.clip(a, -1, 1) * F_MAX)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passos", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--saida", default="ppo_retreinado.pt")
    args = parser.parse_args()
    torch.set_num_threads(2)
    treinar(passos_total=args.passos, seed=args.seed, saida=args.saida)
