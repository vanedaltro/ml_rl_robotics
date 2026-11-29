"""Guia executável de escolha, acompanhado por uma checagem real no MuJoCo CPU."""
import argparse

import mujoco
import numpy as np

XML = """
<mujoco model="guia">
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody><body>
    <joint name="trilho" type="slide" axis="1 0 0"/>
    <geom type="sphere" size=".1" mass="1"/>
  </body></worldbody>
  <actuator><motor joint="trilho" gear="1"/></actuator>
</mujoco>
"""


def recomendar(visao: bool, cuda: bool, lote: bool) -> str:
    if visao:
        return "Avalie Isaac Sim/Lab se precisar de câmeras e cenas complexas."
    if cuda and lote:
        return "Avalie MuJoCo Warp para simulação em lote na GPU."
    return "Comece com MuJoCo na CPU para validar a física e a interface."


def cpu(steps=50):
    if steps < 1:
        raise ValueError("steps precisa ser positivo")
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    data.ctrl[0] = 1.0
    mujoco.mj_step(model, data, nstep=steps)
    return float(data.time), float(data.qpos[0]), float(data.qvel[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("visao", "cuda", "lote"):
        parser.add_argument(f"--{option}", action="store_true")
    args = parser.parse_args()
    print(recomendar(args.visao, args.cuda, args.lote))
    t, x, v = cpu()
    assert np.isfinite([t, x, v]).all()
    print(f"Checagem MuJoCo CPU: t={t:.2f} s, x={x:.4f} m, v={v:.3f} m/s.")
