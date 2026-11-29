"""Identificação residual em dados sintéticos, com LQR e MPC de amostragem."""
import numpy as np
import torch

from pid_lqr import A, B, Q, R, U_MAX, lqr

# Planta apenas sintética. O modelo nominal ignora uma resposta mais lenta.
A_REAL = A.copy()
A_REAL[1, 1] = .95
B_REAL = B * .65


def amostrar(seed, n):
    rng = np.random.default_rng(seed)
    x, u = rng.uniform(-2, 2, (n, 2)), rng.uniform(-1.5, 1.5, (n, 1))
    y = x @ A_REAL.T + u @ B_REAL.T
    return x, u, y


def aprender(seed=100, n=192):
    x, u, y = amostrar(seed, n)
    design = torch.tensor(np.c_[x, u], dtype=torch.float64)
    error = torch.tensor(y - (x @ A.T + u @ B.T), dtype=torch.float64)
    delta = torch.linalg.lstsq(design, error).solution.T.numpy()
    return A + delta[:, :2], B + delta[:, 2:]


def erro(a, b, seed=904):
    x, u, y = amostrar(seed, 256)
    return float(np.sqrt(np.mean((y - x @ a.T - u @ b.T) ** 2)))


def mpc(a, b, horizon=12, n=96, seed=47):
    """Controlador de horizonte móvel: avalia sequências; aplica só a primeira."""
    rng = np.random.default_rng(seed)
    warm = np.zeros(horizon)

    def controle(x):
        inputs = np.clip(warm + rng.normal(0., .6, (n, horizon)), -U_MAX, U_MAX)
        inputs[0] = warm
        states = np.repeat(x[None, :], n, axis=0)
        cost = np.zeros(n)
        for u in inputs.T:
            states = states @ a.T + u[:, None] @ b.T
            cost += (states ** 2) @ Q.diagonal() + R.item() * u ** 2
        cost += 8 * (states ** 2) @ Q.diagonal()
        chosen = inputs[np.argmin(cost)]
        warm[:] = np.r_[chosen[1:], 0.]
        return float(chosen[0])

    return controle


def custo_real(policy, steps=100):
    x = np.array([1.2, -.2])
    cost = 0.
    for _ in range(steps):
        u = float(np.clip(policy(x), -U_MAX, U_MAX))
        cost += float(x @ Q @ x) + R.item() * u ** 2
        x = A_REAL @ x + B_REAL[:, 0] * u
    return float(cost)


if __name__ == "__main__":
    fit = aprender()
    print(f"RMSE um passo, nominal / residual: {erro(A, B):.6f} / {erro(*fit):.6f}")
    for name, (a, b) in (("nominal", (A, B)), ("residual", fit)):
        k = lqr(a, b)
        lqr_cost = custo_real(lambda x: -(k @ x).item())
        mpc_cost = custo_real(mpc(a, b))
        print(f"{name}: custo LQR={lqr_cost:.3f}, custo MPC amostral={mpc_cost:.3f}")
