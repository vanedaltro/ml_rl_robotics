"""Linearização numérica e LQR de quatro estados, só no plano sagital."""
import mujoco
import numpy as np

from wheel_biped import apply_action, reset_model


def sagittal_state(data):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
    return np.array([data.qpos[0], np.arctan2(rotation[2], rotation[8]),
                     data.qvel[0], data.qvel[4]])


def wheel_action(u):
    u = float(np.clip(u, -1, 1))
    return np.array([0, 0, 0, 0, u, u])


def linearize(model, eps=1e-4):
    """Aproxima a transição de 20 ms mantendo os demais estados fixos no reset."""
    equilibrium = mujoco.MjData(model)
    reset_model(model, equilibrium)
    for _ in range(100):
        apply_action(model, equilibrium, wheel_action(0))
    height = equilibrium.qpos[2]
    data = mujoco.MjData(model)

    def transition(s, u):
        reset_model(model, data, pitch=s[1])
        data.qpos[0] = s[0]
        data.qpos[2] = height
        data.qvel[[0, 4]] = s[2:]
        mujoco.mj_forward(model, data)
        apply_action(model, data, wheel_action(u))
        return sagittal_state(data)

    eye = np.eye(4) * eps
    a = np.column_stack([(transition(e, 0) - transition(-e, 0)) / (2 * eps) for e in eye])
    b = (transition(np.zeros(4), eps) - transition(np.zeros(4), -eps))[:, None] / (2 * eps)
    return a, b


def dlqr(a, b, q, r, tol=1e-10, max_iters=4000):
    """Riccati discreta por ponto fixo; falha explicitamente sem convergência."""
    p = q.copy()
    for _ in range(max_iters):
        gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        p_next = q + a.T @ p @ a - a.T @ p @ b @ gain
        p_next = (p_next + p_next.T) / 2
        if np.allclose(p_next, p, atol=tol, rtol=tol):
            return np.linalg.solve(r + b.T @ p_next @ b, b.T @ p_next @ a)
        p = p_next
    raise RuntimeError("Riccati não convergiu; verifique estabilizabilidade e pesos.")


class SagittalLQR:
    def __init__(self, model):
        self.a, self.b = linearize(model)
        self.k = dlqr(self.a, self.b, np.diag([1, 10, 1, 1]), np.eye(1))

    def act(self, data):
        return wheel_action((-self.k @ sagittal_state(data))[0])
