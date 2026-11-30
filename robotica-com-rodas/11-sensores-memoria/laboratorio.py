"""Observabilidade parcial: o mesmo LQR recebe quatro estimativas de estado."""
import argparse
import csv
import os
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import mujoco
import numpy as np
import scipy
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PLANTA = Path(os.environ.get("CARRINHO_LAB", HERE.parent / "08-carrinho-pendulo"))
sys.path.insert(0, str(PLANTA))
from comum import DT, F_MAX, X_MAX, angulo, aplicar, estado, novo, reiniciar
from lqr import ganho_lqr

HORIZONTE = 500
PERFIS = {"nominal": (100_000, 0., False), "ruido": (100_000, 1., False),
          "stress": (200_000, 0., True)}
METODOS = ("completo", "uma_leitura", "duas_leituras", "gru")
ESCALA = np.array([2., 1., 3., 8.], dtype=np.float32)
RUIDO = np.array([.005, .004])  # m, rad


def diferenca(atual, anterior):
    return np.array([atual[0]-anterior[0], angulo(atual[1]-anterior[1])]) / DT


def sensor(s, rng, escala_ruido):
    z = s[:2].copy()
    if escala_ruido:
        z += rng.normal(0., RUIDO * escala_ruido)
    z[1] = angulo(z[1])
    return z


def entrada(z, derivada):
    return (np.r_[z, derivada] / ESCALA).astype(np.float32)


def forca(k, s):
    return float(np.clip(-np.dot(k, s), -F_MAX, F_MAX))


class Estimador(nn.Module):
    """GRU causal. Recebe medidas e a diferença atual; estima apenas velocidades."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(4, 24, batch_first=True)
        self.out = nn.Linear(24, 2)

    def forward(self, x, h=None):
        a, h = self.gru(x, h)
        return self.out(a), h


class Controlador:
    def __init__(self, modo, ganho, modelo=None):
        if modo not in METODOS or (modo == "gru" and modelo is None):
            raise ValueError("Configuração de controlador inválida")
        self.modo, self.ganho, self.modelo = modo, ganho, modelo
        self.reiniciar()

    def reiniciar(self):
        self.anterior, self.h = None, None

    def estimar(self, o):
        if self.modo == "completo":
            return o
        if self.modo == "uma_leitura":
            return np.r_[o, 0., 0.]
        primeira = self.anterior is None
        v = np.zeros(2) if primeira else diferenca(o, self.anterior)
        self.anterior = o.copy()
        if self.modo == "gru":
            x = torch.from_numpy(entrada(o, v)).reshape(1, 1, 4)
            # Atualiza a memória mesmo no primeiro passo; velocidades iniciais conhecidas.
            with torch.inference_mode():
                y, self.h = self.modelo(x, self.h)
                if not primeira:
                    v = y[0, 0].numpy() * ESCALA[2:]
        return np.r_[o, v]

    def agir(self, o):
        return forca(self.ganho, self.estimar(o))


def gerar_treino(m, d, ganho, seed, n=300, passos=80):
    """Velocidades do simulador são alvos de treino, nunca entradas da GRU."""
    rng = np.random.default_rng(seed)
    xs, ys = np.empty((n, passos, 4), np.float32), np.empty((n, passos, 2), np.float32)
    for i in range(n):
        reiniciar(m, d, rng.uniform(-.65, .65), rng.uniform(-.25, .25))
        escala = rng.choice([0., .5, 1., 1., 1., 1.4])
        anterior = None
        for t in range(passos):
            s = estado(d)
            z = sensor(s, rng, escala)
            v = np.zeros(2) if anterior is None else diferenca(z, anterior)
            xs[i, t], ys[i, t] = entrada(z, v), s[2:] / ESCALA[2:]
            anterior = z
            # Perturbações diversificam a coleta; não são entradas da GRU.
            aplicar(m, d, forca(ganho, s) + rng.normal(0., 1.8))
    return torch.from_numpy(xs), torch.from_numpy(ys)


def treinar(m, d, ganho, seed, n=300, epochs=40):
    torch.manual_seed(seed)
    x, y = gerar_treino(m, d, ganho, seed, n)
    modelo = Estimador()
    ot = torch.optim.Adam(modelo.parameters(), lr=.004)
    for _ in range(epochs):
        for ids in torch.randperm(n).split(24):
            pred, _ = modelo(x[ids])
            loss = (pred-y[ids]).square().mean()
            ot.zero_grad(set_to_none=True)
            loss.backward()
            ot.step()
    return modelo.eval()


def condicao(seed, stress):
    # Reprodução das condições iniciais e das sementes do capítulo PPO × SAC × TD3.
    rng = np.random.default_rng(seed)
    if stress:
        theta = rng.choice([-1, 1]) * rng.uniform(.75, 1.25)
        return float(theta), float(rng.uniform(-.40, .40))
    return float(rng.uniform(-.65, .65)), float(rng.uniform(-.25, .25))


def episodio(m, d, ctrl, seed, escala_ruido, stress, horizonte=HORIZONTE):
    theta, x = condicao(seed, stress)
    reiniciar(m, d, theta, x)
    ctrl.reiniciar()
    rng = np.random.default_rng(seed + 900_000)
    seq = []
    tempos = []
    for _ in range(horizonte):
        s = estado(d)
        o = sensor(s, rng, escala_ruido)
        # No perfil ruidoso, as posições são igualmente ruidosas em todos os
        # métodos; somente completo recebe as velocidades privilegiadas.
        o = np.r_[o, s[2:]] if ctrl.modo == "completo" else o
        t = perf_counter_ns()
        u = ctrl.agir(o)
        tempos.append(perf_counter_ns() - t)
        aplicar(m, d, u)
        s = estado(d)
        seq.append(bool(abs(s[0]) < .2 and abs(s[1]) < .05))
        trilho = abs(s[0]) > X_MAX
        invalido = not np.isfinite(s).all()
        if trilho or invalido:
            break
    return dict(eval_seed=seed, x0_m=x, theta0_rad=theta, passos=len(seq),
                estabilizou=bool(len(seq)==horizonte and horizonte>=round(1/DT)
                                 and all(seq[-round(1/DT):]) and not trilho and not invalido),
                saiu_trilho=bool(trilho), invalido=invalido), tempos


def avaliar(m, d, ganho, n, n_train, epochs, sementes_treino, perfis, out):
    casos, resumo = [], []
    treino = []
    for seed_train in sementes_treino:
        mod = treinar(m, d, ganho, seed_train, n_train, epochs)
        treino.append(seed_train)
        for perfil in perfis:
            s0, noise, stress = PERFIS[perfil]
            # Intercala métodos por cenário e alterna a ordem inicial para reduzir viés de aquecimento.
            cs = {k: Controlador(k, ganho, mod) for k in METODOS}
            tempos = {k: [] for k in METODOS}
            dados = {k: [] for k in METODOS}
            for k, c in cs.items():
                c.reiniciar()
                for _ in range(32):
                    c.agir(np.zeros(4 if k == "completo" else 2))
            for i in range(n):
                for k in (*METODOS[i % 4:], *METODOS[:i % 4]):
                    row, t = episodio(m, d, cs[k], s0 + i, noise, stress)
                    row = dict(perfil=perfil, metodo=k, treino_seed=seed_train, **row)
                    casos.append(row)
                    dados[k].append(row)
                    tempos[k].extend(t)
            for k in METODOS:
                t = np.array(tempos[k])
                resumo.append(dict(perfil=perfil, metodo=k, treino_seed=seed_train,
                                   episodios=n, estabilizou=sum(r["estabilizou"] for r in dados[k]),
                                   trilho=sum(r["saiu_trilho"] for r in dados[k]),
                                   invalidos=sum(r["invalido"] for r in dados[k]), acoes=len(t),
                                   p50_us=float(np.median(t)/1000),
                                   p95_us=float(np.percentile(t,95)/1000),
                                   max_us=float(t.max()/1000), acima_10_ms=int((t>1e7).sum())))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodios.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(casos[0]), lineterminator="\n")
        w.writeheader(); w.writerows(casos)
    ret = dict(plataforma=platform.platform(), python=platform.python_version(), numpy=np.__version__,
               scipy=scipy.__version__, mujoco=mujoco.__version__, torch=torch.__version__,
               dt_s=DT, horizonte_passos=HORIZONTE, treino_coletas=n_train, epochs=epochs,
               treino_seeds=treino, resumo=resumo)
    (out / "resumo.json").write_text(json.dumps(ret, indent=2)+"\n")
    return ret


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodios", type=int, default=30)
    p.add_argument("--coletas", type=int, default=300)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seeds", type=int, nargs="+", default=[11,23,37])
    p.add_argument("--perfis", choices=list(PERFIS), nargs="+", default=list(PERFIS))
    p.add_argument("--saida", type=Path, default=Path("resultados"))
    a = p.parse_args()
    if not (0 < a.episodios <= 100_000 and a.coletas > 0 and a.epochs > 0
            and len(set(a.seeds))==len(a.seeds) and all(0 <= s < 100_000 for s in a.seeds)
            and len(set(a.perfis))==len(a.perfis)):
        p.error("Parâmetros inválidos; sementes de treino únicas entre 0 e 99.999.")
    torch.set_num_threads(1)
    m, d = novo()
    k, _, _ = ganho_lqr(m)
    ret = avaliar(m, d, k.ravel(), a.episodios, a.coletas, a.epochs, a.seeds, a.perfis, a.saida)
    print(json.dumps(ret, indent=2))


if __name__ == "__main__":
    main()
