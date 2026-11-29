"""LQR: linearizar o carrinho-pêndulo em pé com o MuJoCo e calcular o ganho ótimo K."""
import mujoco
import numpy as np
import scipy.linalg

from comum import SUBPASSOS, novo, estado


def linearizar(m):
    """A, B de UMA decisão (5 passos de 2 ms com a força constante), em torno de x = theta = 0."""
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    nx = 2 * m.nv
    A1, B1 = np.zeros((nx, nx)), np.zeros((nx, m.nu))
    mujoco.mjd_transitionFD(m, d, 1e-6, True, A1, B1, None, None)
    # Segurar a força por SUBPASSOS passos: A = A1^n, B = (I + A1 + ... + A1^(n-1)) B1
    A, B, P = np.eye(nx), np.zeros((nx, m.nu)), np.eye(nx)
    for _ in range(SUBPASSOS):
        B = B + P @ B1
        P = A1 @ P
    A = P
    return A, B


def ganho_lqr(m, Q=(10.0, 100.0, 1.0, 1.0), R=0.01):
    """Estado [x, theta, x_vel, theta_vel]; Q pesa cada um, R pesa a força."""
    A, B = linearizar(m)
    Qm, Rm = np.diag(Q), np.array([[R]])
    P = scipy.linalg.solve_discrete_are(A, B, Qm, Rm)
    K = np.linalg.solve(Rm + B.T @ P @ B, B.T @ P @ A)
    return K, A, B


class LQR:
    nome = "LQR"

    def __init__(self, m, **kw):
        self.K, self.A, self.B = ganho_lqr(m, **kw)

    def reiniciar(self):
        pass

    def agir(self, m, d):
        return float(-(self.K @ estado(d))[0])


if __name__ == "__main__":
    m, d = novo()
    K, A, B = ganho_lqr(m)
    np.set_printoptions(precision=4, suppress=True)
    print("A =\n", A, "\nB =", B.ravel())
    print("K =", K.ravel())
    print("polos em malha fechada:", np.abs(np.linalg.eigvals(A - B @ K)))
