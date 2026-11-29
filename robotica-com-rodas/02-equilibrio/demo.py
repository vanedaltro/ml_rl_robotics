"""Compara PD e LQR sagital no mesmo MJCF, a 50 decisões por segundo."""
import argparse
import json
from collections import deque

import mujoco
import numpy as np

from lqr_sagital import SagittalLQR, sagittal_state
from wheel_biped import CONTROL_DT, apply_action, load_model, pd_action, reset_model


def run(model, controller, pitch, steps, delay_steps):
    data = mujoco.MjData(model)
    reset_model(model, data, pitch)
    queue = deque(np.zeros(6) for _ in range(delay_steps))
    effort, max_abs_pitch = 0.0, abs(pitch)
    fell = False
    for k in range(steps):
        proposed = controller(data)
        queue.append(proposed)
        action = queue.popleft()
        apply_action(model, data, action)
        effort += float(np.sum(action**2)) * CONTROL_DT
        s = sagittal_state(data)
        max_abs_pitch = max(max_abs_pitch, abs(s[1]))
        if abs(s[1]) > 0.8 or data.qpos[2] < 0.15:
            fell = True
            break
    return {"passos": k + 1, "queda": fell, "pico_rad": round(max_abs_pitch, 6),
            "inclinacao_final_rad": round(s[1], 6), "posicao_final_m": round(s[0], 6),
            "integral_acao_normalizada_ao_quadrado": round(effort, 6)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pitch", type=float, default=0.06)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--delay-steps", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1 or args.delay_steps < 0 or not np.isfinite(args.pitch):
        parser.error("Use passos positivos, atraso não negativo e inclinação finita.")
    model = load_model()
    lqr = SagittalLQR(model)
    result = {"pitch_inicial_rad": args.pitch, "atraso_s": args.delay_steps * CONTROL_DT,
              "rho_linear": float(np.max(np.abs(np.linalg.eigvals(lqr.a - lqr.b @ lqr.k)))),
              "ganho_lqr": lqr.k.tolist()}
    for name, controller in [("pd", lambda d: pd_action(model, d)), ("lqr", lqr.act)]:
        result[name] = run(model, controller, args.pitch, args.steps, args.delay_steps)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
