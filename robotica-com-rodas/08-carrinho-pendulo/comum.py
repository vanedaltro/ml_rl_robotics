"""Peças comuns: carregar o modelo, reiniciar, ler o estado, aplicar a força e simular um controlador."""
import time
from pathlib import Path

import mujoco
import numpy as np

XML = str(Path(__file__).with_name("carrinho_pendulo.xml"))
SUBPASSOS = 5                 # 5 x 2 ms = decisão a cada 10 ms (100 Hz)
PASSO_FISICA = 0.002
DT = PASSO_FISICA * SUBPASSOS
F_MAX = 15.0                  # N, igual ao ctrlrange do MJCF
X_MAX = 1.95                  # perto do batente = falha


def novo(escala_haste=1.0):
    """Modelo separado para o ambiente; escala massa e inércia da haste."""
    if not np.isfinite(escala_haste) or escala_haste <= 0:
        raise ValueError("A escala da haste deve ser positiva e finita")
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    if not np.isclose(m.opt.timestep, PASSO_FISICA):
        raise ValueError("O passo de física mudou; revise o período de controle")
    if escala_haste != 1.0:
        haste = m.body("haste").id
        m.body_mass[haste] *= escala_haste
        m.body_inertia[haste] *= escala_haste
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
    return m, d


def reiniciar(m, d, theta0, x0=0.0):
    mujoco.mj_resetData(m, d)
    d.qpos[:] = [x0, theta0]
    mujoco.mj_forward(m, d)


def angulo(th):
    """Leva o ângulo para (-pi, pi]: 0 = de pé."""
    return (th + np.pi) % (2 * np.pi) - np.pi


def estado(d):
    """[x, theta, x_vel, theta_vel] com theta em (-pi, pi]."""
    return np.array([d.qpos[0], angulo(d.qpos[1]), d.qvel[0], d.qvel[1]])


def aplicar(m, d, u):
    d.ctrl[0] = np.clip(u, -F_MAX, F_MAX)
    for _ in range(SUBPASSOS):
        mujoco.mj_step(m, d)


def simular(controlador, theta0, segundos=6.0, x0=0.0, m=None, d=None):
    """Avalia a decisão de controle e a trajetória física, separadamente."""
    if segundos < 1.0 or not np.isfinite(segundos):
        raise ValueError("O teste precisa de pelo menos um segundo finito")
    if (m is None) != (d is None):
        raise ValueError("Forneça modelo e dados juntos")
    if m is None:
        m, d = novo()
    reiniciar(m, d, theta0, x0)
    controlador.reiniciar()
    n = int(round(segundos / DT))
    janela = int(round(1.0 / DT))
    traj = np.zeros((n, 5))
    tempo_calc = np.empty(n)
    saiu = abs(d.qpos[0]) > X_MAX
    k = 0
    while k < n and not saiu:
        t0 = time.perf_counter()
        u = float(np.clip(controlador.agir(m, d), -F_MAX, F_MAX))
        tempo_calc[k] = time.perf_counter() - t0
        if not np.isfinite(u):
            saiu = True
            break
        aplicar(m, d, u)
        traj[k, :4] = estado(d)  # mede após a ação, incluindo o estado final
        traj[k, 4] = u
        k += 1
        saiu = abs(d.qpos[0]) > X_MAX or not np.isfinite(traj[k - 1]).all()
    traj, tempo_calc = traj[:k], tempo_calc[:k]
    em_faixa = (np.abs(traj[:, 1]) < 0.05) & (np.abs(traj[:, 0]) < 0.2)
    ok = not saiu and k == n and bool(em_faixa[-janela:].all())
    fora = np.flatnonzero(~em_faixa)
    return {
        "ok": ok,
        "traj": traj,
        "t_acom": float((fora[-1] + 1) * DT) if ok and len(fora) else (0.0 if ok else None),
        "calc_us": float(np.median(tempo_calc) * 1e6) if k else None,
        "calc_max_us": float(np.max(tempo_calc) * 1e6) if k else None,
        "tempos_us": tempo_calc * 1e6,
        "esforco": float(np.mean(traj[:, 4] ** 2)) if k else None,
        "fora_do_trilho_ou_invalido": bool(saiu),
    }
