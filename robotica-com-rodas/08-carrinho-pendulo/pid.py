"""PID em cascata: a malha de fora decide quanto inclinar o pêndulo para trazer o carrinho de volta,
a malha de dentro (PID no ângulo) faz o pêndulo seguir essa inclinação."""
import numpy as np

from comum import DT, estado

# Ganhos ajustados à mão em simulação. ajustar_pid() faz uma busca automática a partir deles, mas tende a
# exagerar (kp enorme, ki negativo): ganhos modestos toleram melhor ruído e atraso.
GANHOS = {"kp": 80.0, "ki": 20.0, "kd": 12.0, "kx": 0.12, "kv": 0.18, "incl_max": 0.25}


class PID:
    nome = "PID"

    def __init__(self, kp, ki, kd, kx, kv, incl_max=0.25):
        self.kp, self.ki, self.kd, self.kx, self.kv, self.incl_max = kp, ki, kd, kx, kv, incl_max
        self.reiniciar()

    def reiniciar(self):
        self.integral = 0.0

    def agir(self, m, d):
        x, th, xv, thv = estado(d)
        # Malha de fora (PD na posição): carrinho à direita (x > 0) -> pede o pêndulo inclinado
        # para a esquerda; para segurá-lo assim, a malha de dentro acelera o carrinho para a esquerda.
        alvo = np.clip(-(self.kx * x + self.kv * xv), -self.incl_max, self.incl_max)
        e = th - alvo
        self.integral = np.clip(self.integral + e * DT, -0.5, 0.5)     # anti-windup
        return self.kp * e + self.ki * self.integral + self.kd * thv


def ajustar_pid(inicio=None):
    """Busca de ganhos por Nelder-Mead: minimiza erro + esforço em vários ângulos iniciais."""
    from scipy.optimize import minimize
    from comum import novo, simular
    m, d = novo()
    nomes = ["kp", "ki", "kd", "kx", "kv"]
    x0 = [GANHOS[n] for n in nomes] if inicio is None else inicio

    def custo(v):
        c = PID(*v)
        total = 0.0
        for th0 in (0.05, 0.15, 0.25, 0.35):
            r = simular(c, th0, segundos=6.0, m=m, d=d)
            tr = r["traj"]
            if not r["ok"]:
                total += 100.0 + 10 * (6.0 - len(tr) * DT)
            total += np.mean(tr[:, 1] ** 2) * 50 + np.mean(tr[:, 0] ** 2) + 1e-4 * r["esforco"]
        return total

    res = minimize(custo, x0, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4})
    return dict(zip(nomes, res.x)), res.fun


if __name__ == "__main__":
    g, f = ajustar_pid()
    print({k: round(v, 3) for k, v in g.items()}, "custo", round(f, 4))
