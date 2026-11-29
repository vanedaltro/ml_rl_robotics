"""Comparação reproduzível entre PID, LQR, MPC e PPO no mesmo MuJoCo."""
import argparse
import json
import platform
from pathlib import Path

import mujoco
import numpy as np
import scipy
import torch

from comum import DT, novo, simular
from lqr import LQR
from mpc import MPC
from pid import GANHOS, PID
from ppo import PPO


class ComAtraso:
    """Retarda o comando por k decisões; não simula a latência medida."""
    def __init__(self, c, k):
        if k < 0:
            raise ValueError("O atraso não pode ser negativo")
        self.c, self.k, self.nome = c, k, c.nome

    def reiniciar(self):
        self.c.reiniciar()
        self.fila = [0.0] * self.k

    def agir(self, m, d):
        self.fila.append(self.c.agir(m, d))
        return self.fila.pop(0)


def medir(c, graus, m, d, segundos=8.0, atraso=0):
    if atraso:
        c = ComAtraso(c, atraso)
    r = simular(c, np.radians(graus), segundos=segundos, m=m, d=d)
    tempos = r["tempos_us"]
    return {
        "angulo_graus": graus, "sucesso": r["ok"], "acomodacao_s": r["t_acom"],
        "decisoes": len(tempos), "mediana_us": r["calc_us"],
        "p95_us": float(np.percentile(tempos, 95)) if len(tempos) else None,
        "p99_us": float(np.percentile(tempos, 99)) if len(tempos) else None,
        "max_us": r["calc_max_us"],
        "acima_periodo_pct": float(100 * np.mean(tempos > DT * 1e6)) if len(tempos) else None,
    }


def executar(angulos, segundos, amostras, horizonte, seed, executar_robustez=True,
             controladores=("PID", "LQR", "MPC", "PPO"), checkpoint=None, atrasos=(2, 4, 7, 10)):
    # A planta perturbada não é informada a nenhum dos controladores.
    m, d = novo()
    m2, d2 = novo(1.5)
    fabricas = {"PID": lambda: PID(**GANHOS), "LQR": lambda: LQR(m),
                "MPC": lambda: MPC(m, amostras=amostras, horizonte=horizonte, seed=seed),
                "PPO": lambda: PPO(checkpoint) if checkpoint else PPO()}
    res = {
        "config": {"angulos": angulos, "segundos": segundos, "periodo_ms": DT * 1e3,
                   "amostras_mpc": amostras, "horizonte_mpc_decisoes": horizonte,
                   "seed_mpc": seed, "cpu": platform.machine(), "sistema": platform.system(),
                   "python": platform.python_version(), "mujoco": mujoco.__version__,
                   "scipy": scipy.__version__, "numpy": np.__version__, "torch": torch.__version__,
                   "checkpoint": Path(checkpoint).name if checkpoint else "ppo_carrinho.pt"},
        "controladores": {},
    }
    for nome in controladores:
        c = fabricas[nome]()
        nominal = []
        for a in angulos:
            caso = medir(c, a, m, d, segundos)
            nominal.append(caso)
            print(f"{nome:4s} {a:+4g}° {'ok' if caso['sucesso'] else 'falha':5s} "
                  f"mediana {caso['mediana_us']:9.1f} µs", flush=True)
        robustez = {}
        if executar_robustez:
            robustez = {"haste_mais_pesada": medir(c, 15, m2, d2, segundos)}
            robustez.update({f"atraso_{int(k * DT * 1000)}ms": medir(c, 15, m, d, segundos, k)
                             for k in atrasos})
        res["controladores"][nome] = {"nominal": nominal, "robustez": robustez}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--perfil", choices=["rapido", "amostra", "completo"], default="rapido")
    p.add_argument("--amostras", type=int, default=None)
    p.add_argument("--horizonte", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--controlador", choices=["PID", "LQR", "MPC", "PPO"], action="append")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--sem-robustez", action="store_true")
    p.add_argument("--saida", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    perfis = {
        "rapido": ([0, -15, 15], 3, 8, 20, (2,)),
        "amostra": ([0, -15, 15, -40, 40, 180], 8, 32, 60, (2, 4, 7)),
        "completo": (list(range(-170, 181, 10)), 8, 256, 60, (2, 4, 7, 10)),
    }
    angulos, segundos, N, H, atrasos = perfis[args.perfil]
    resultado = executar(angulos, segundos, N if args.amostras is None else args.amostras,
                         H if args.horizonte is None else args.horizonte, args.seed,
                         not args.sem_robustez, args.controlador or ("PID", "LQR", "MPC", "PPO"),
                         args.checkpoint, atrasos)
    saida = args.saida or Path(f"resultados-{args.perfil}.json")
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(resultado, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Resultados: {saida}")
    for nome, dados in resultado["controladores"].items():
        if dados["robustez"]:
            print(nome, {k: v["sucesso"] for k, v in dados["robustez"].items()})


if __name__ == "__main__":
    main()
