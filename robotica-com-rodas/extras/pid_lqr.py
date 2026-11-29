"""PID e LQR no mesmo sistema discreto de massa e amortecimento."""
import numpy as np

DT = .05
A = np.array([[1., DT], [0., 1. - .2 * DT]])
B = np.array([[0.], [DT]])
Q = np.diag([4., .8])
R = np.array([[.8]])
U_MAX = 2.


def lqr(a, b, q=Q, r=R):
    """Riccati discreto por iteração até a convergência, modelo didático."""
    p = q.copy()
    for _ in range(10_000):
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        novo = q + a.T @ p @ (a - b @ k)
        if np.max(np.abs(novo - p)) < 1e-10:
            return np.linalg.solve(r + b.T @ novo @ b, b.T @ novo @ a)
        p = novo
    raise RuntimeError("Riccati não convergiu")


class PID:
    def __init__(self, kp=2.2, ki=.2, kd=1.6):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.

    def agir(self, state):
        pos, vel = state
        error = -pos
        candidate = self.integral + DT * error
        requested = self.kp * error + self.ki * candidate - self.kd * vel
        if abs(requested) <= U_MAX:
            self.integral = candidate  # não acumula durante a saturação
        return requested


def simular(policy, initial=(1.0, 0.0), steps=160):
    x = np.array(initial, dtype=float)
    states, inputs = [x.copy()], []
    for _ in range(steps):
        u = np.clip(float(policy(x)), -U_MAX, U_MAX)
        x = A @ x + B[:, 0] * u
        states.append(x.copy())
        inputs.append(u)
    return np.array(states), np.array(inputs)


if __name__ == "__main__":
    k = lqr(A, B)
    for name, fn in (("PID", PID().agir), ("LQR", lambda x: -(k @ x).item())):
        x, u = simular(fn)
        print(f"{name}: posição final {x[-1, 0]:+.4f}; pico de |u| {max(abs(u)):.3f}; "
              f"erro absoluto médio {abs(x[:, 0]).mean():.4f}")
