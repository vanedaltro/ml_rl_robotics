"""Carrega o MJCF e compara a mesma largada com e sem o PD."""
import argparse
import json

import mujoco
import numpy as np

from wheel_biped import CONTROL_DT, apply_action, load_model, observe, pd_action, pitch_from_gravity, reset_model


def simulate(model, initial_pitch, steps, controller):
    data = mujoco.MjData(model)
    reset_model(model, data, initial_pitch)
    max_pitch = abs(initial_pitch)
    fell = False
    for i in range(steps):
        action = pd_action(model, data) if controller == "pd" else np.zeros(6)
        apply_action(model, data, action)
        pitch = pitch_from_gravity(observe(model, data, (0, 0), action)[:3])
        max_pitch = max(max_pitch, abs(pitch))
        if abs(pitch) > 0.8 or data.qpos[2] < 0.15:
            fell = True
            break
    return {"passos": i + 1, "segundos": round(data.time, 6), "queda": fell,
            "inclinacao_final_rad": round(pitch, 6), "pico_rad": round(max_pitch, 6)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pitch", type=float, default=0.06, help="Inclinação inicial em radianos.")
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.pitch):
        parser.error("Use pelo menos um passo e uma inclinação finita.")
    model = load_model()
    print(json.dumps({"qpos": model.nq, "qvel": model.nv, "atuadores": model.nu,
                      "passo_fisica_s": model.opt.timestep, "passo_controle_s": CONTROL_DT,
                      **{name: simulate(model, args.pitch, args.steps, name)
                         for name in ("zero", "pd")}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
