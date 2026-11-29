"""Componentes MuJoCo CPU do modelo didático da série."""
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).with_name("wheel_biped.xml")
SUBSTEPS = 10
CONTROL_DT = 0.02
WHEEL_RADIUS = 0.06
JOINTS = ("quadril_e", "joelho_e", "quadril_d", "joelho_d", "eixo_e", "eixo_d")
ACTION_SCALE = np.array([0.6, 1.2, 0.6, 1.2, 30.0, 30.0])
GRAVITY = np.array([0.0, 0.0, -1.0])


def load_model():
    return mujoco.MjModel.from_xml_path(str(XML))


def reset_model(model, data, pitch=0.0):
    mujoco.mj_resetDataKeyframe(model, data, model.key("em_pe").id)
    data.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
    mujoco.mj_forward(model, data)


def observe(model, data, command, last_action):
    """24 entradas, em ordem fixa; não usa posição global nem velocidade linear."""
    del model
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, data.sensor("quat").data)
    gravity = rot.reshape(3, 3).T @ GRAVITY
    return np.concatenate((
        gravity,
        data.sensor("gyro").data,
        [data.sensor("q_" + joint).data[0] for joint in JOINTS[:4]],
        [0.1 * data.sensor("v_" + joint).data[0] for joint in JOINTS],
        command,
        last_action,
    )).astype(np.float32)


def action_to_ctrl(action):
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (6,) or not np.isfinite(action).all():
        raise ValueError("Use seis ações finitas.")
    return np.clip(action, -1.0, 1.0) * ACTION_SCALE


def apply_action(model, data, action, substeps=SUBSTEPS):
    data.ctrl[:] = action_to_ctrl(action)
    mujoco.mj_step(model, data, nstep=substeps)
    # Sensores e outras grandezas derivadas passam a refletir o estado atual.
    mujoco.mj_forward(model, data)


def pitch_from_gravity(gravity):
    return float(np.arctan2(gravity[0], -gravity[2]))


def pd_action(model, data, velocity_target=0.0):
    """Referência sagital; usa posição/velocidade privilegiadas da simulação."""
    pitch = pitch_from_gravity(observe(model, data, (0, 0), np.zeros(6))[:3])
    vx = data.qvel[0]
    pitch_rate = data.sensor("gyro").data[1]
    x_hold = 0.3 * data.qpos[0] if abs(velocity_target) < 1e-8 else 0.0
    target_rad_s = (
        vx + pitch + 0.2 * pitch_rate + (vx - velocity_target) + x_hold
    ) / WHEEL_RADIUS
    wheel = np.clip(target_rad_s / ACTION_SCALE[-1], -1.0, 1.0)
    return np.array([0, 0, 0, 0, wheel, wheel])
