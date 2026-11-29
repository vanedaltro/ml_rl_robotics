"""Assistir um controlador no visualizador do MuJoCo (precisa de tela).

    python ver.py lqr 20          # LQR partindo de 20 graus
    python ver.py mpc 180         # MPC tenta levantar o pêndulo do estado pendurado
    python ver.py ppo 180
    python ver.py pid 10
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from comum import DT, aplicar, novo, reiniciar

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("nome", nargs="?", default="lqr", choices=["pid", "lqr", "mpc", "ppo"])
p.add_argument("graus", nargs="?", type=float, default=20)
p.add_argument("--amostras", type=int, default=32)
p.add_argument("--checkpoint")
args = p.parse_args()
nome, graus = args.nome, args.graus
m, d = novo()
if nome == "pid":
    from pid import GANHOS, PID
    c = PID(**GANHOS)
elif nome == "lqr":
    from lqr import LQR
    c = LQR(m)
elif nome == "mpc":
    from mpc import MPC
    c = MPC(m, amostras=args.amostras)
else:
    from ppo import PPO
    c = PPO(args.checkpoint) if args.checkpoint else PPO()

reiniciar(m, d, np.radians(graus))
c.reiniciar()
with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running() and d.time < 20:
        t0 = time.time()
        aplicar(m, d, c.agir(m, d))
        v.sync()
        time.sleep(max(0.0, DT - (time.time() - t0)))   # o MPC é mais lento que o tempo real em Python
