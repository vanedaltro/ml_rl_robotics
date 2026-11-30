"""Três laboratórios de JAX em CPU: transformações, EDO e controle."""
from functools import partial
from time import perf_counter
import argparse
import json

import jax
import jax.numpy as jnp
from jax import lax


def loss_pontual(w, x, y):
    """Erro quadrático de uma observação para a regressão y ≈ w*x."""
    return (w * x - y) ** 2


gradientes_por_exemplo = jax.jit(jax.vmap(jax.grad(loss_pontual), in_axes=(None, 0, 0)))


def regressao_ml():
    x = jnp.array([-2., -1., 0., 1., 2.])
    y = 3. * x

    @jax.jit
    def passo(w):
        return w - 0.1 * gradientes_por_exemplo(w, x, y).mean()

    w = jnp.array(0.)
    for _ in range(30):
        w = passo(w)
    return w, gradientes_por_exemplo(jnp.array(0.), x, y)


def rk4(rhs, estado, entrada, dt):
    """Um passo Runge–Kutta explícito de ordem quatro, entrada fixa no passo."""
    k1 = rhs(estado, entrada)
    k2 = rhs(estado + dt * k1 / 2, entrada)
    k3 = rhs(estado + dt * k2 / 2, entrada)
    k4 = rhs(estado + dt * k3, entrada)
    return estado + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def rhs_oscilador(estado, omega):
    x, v = estado
    return jnp.stack((v, -omega**2 * x))


@partial(jax.jit, static_argnames=("passos",))
def oscilador(omega, dt=0.025, passos=160):
    """Resolve x'' = -omega² x com x(0)=1, x'(0)=0; devolve [tempo, 2]."""
    omega = jnp.asarray(omega, dtype=jnp.result_type(omega, float))
    inicial = jnp.array([1., 0.], dtype=omega.dtype)

    def avanca(estado, _):
        novo = rk4(rhs_oscilador, estado, omega, dt)
        return novo, novo

    _, estados = lax.scan(avanca, inicial, xs=None, length=passos)
    return jnp.concatenate((inicial[None, :], estados))


def ajusta_omega(x_observado, dt=0.025):
    """Recupera frequência positiva partindo de 1.2 rad/s; sem ruído no demo."""
    passos = x_observado.size - 1

    def loss(log_omega):
        previsto = oscilador(jnp.exp(log_omega), dt, passos)[:, 0]
        return jnp.mean((previsto - x_observado) ** 2)

    @jax.jit
    def avanca(log_omega, _):
        valor, gradiente = jax.value_and_grad(loss)(log_omega)
        return log_omega - 0.04 * gradiente, valor

    final, perdas = lax.scan(avanca, jnp.log(jnp.array(1.2)), None, length=120)
    return jnp.exp(final), perdas


def rhs_carrinho(estado, forca):
    """Carrinho e haste ideal, sem atrito/trilho; ângulo zero = haste para cima."""
    _, velocidade, theta, omega = estado
    massa_carrinho, massa_haste, meia_haste, g = 1., 0.1, 0.5, 9.81
    massa_total = massa_carrinho + massa_haste
    seno, cosseno = jnp.sin(theta), jnp.cos(theta)
    termo = (forca + massa_haste * meia_haste * omega**2 * seno) / massa_total
    theta_dd = (g * seno - cosseno * termo) / (
        meia_haste * (4 / 3 - massa_haste * cosseno**2 / massa_total)
    )
    x_dd = termo - massa_haste * meia_haste * theta_dd * cosseno / massa_total
    return jnp.stack((velocidade, x_dd, omega, theta_dd))


@partial(jax.jit, static_argnames=("passos",))
def trajetoria_carrinho(inicial, pesos, dt=0.02, passos=48):
    """Política contínua f=10*tanh(w·s), custo suave; devolve estados e ações."""
    def avanca(estado, _):
        forca = 10. * jnp.tanh(jnp.dot(pesos, estado))
        novo = rk4(rhs_carrinho, estado, forca, dt)
        return novo, (novo, forca)

    _, (estados, forcas) = lax.scan(avanca, inicial, None, length=passos)
    return jnp.concatenate((inicial[None, :], estados)), forcas


carrinhos_em_lote = jax.jit(jax.vmap(trajetoria_carrinho, in_axes=(0, None)))


def custo_carrinho(pesos, iniciais):
    estados, forcas = carrinhos_em_lote(iniciais, pesos)
    x, v, theta, omega = [estados[:, 1:, i] for i in range(4)]
    custos = 0.1*x**2 + 0.01*v**2 + 2*(1-jnp.cos(theta)) + 0.025*omega**2
    return jnp.mean(custos + 0.002*forcas**2)


grad_carrinho = jax.jit(jax.value_and_grad(custo_carrinho))


def otimiza_politica(pesos, iniciais):
    """Ajusta ganho por descida de gradiente num modelo físico conhecido."""
    for _ in range(32):
        _, gradiente = grad_carrinho(pesos, iniciais)
        pesos = pesos - 0.06 * gradiente
    return pesos


def metricas():
    w, exemplo = regressao_ml()
    alvo_omega = jnp.array(1.7)
    t = jnp.arange(161) * 0.025
    x_exato = jnp.cos(alvo_omega * t)
    x_rk4 = oscilador(alvo_omega)[:, 0]
    omega, perdas = ajusta_omega(x_exato)
    angulos = jnp.linspace(-0.12, 0.12, 64)
    iniciais = jnp.zeros((64, 4)).at[:, 2].set(angulos)
    pesos = jnp.array([0., 0., 0.7, 0.18])

    # A primeira execução inclui rastreio/compilação (ou cache) e execução.
    inicio = perf_counter()
    estados, forcas = carrinhos_em_lote(iniciais, pesos)
    jax.block_until_ready((estados, forcas))
    primeira_ms = 1000 * (perf_counter() - inicio)
    inicio = perf_counter()
    for _ in range(30):
        jax.block_until_ready(carrinhos_em_lote(iniciais, pesos))
    aquecida_ms = 1000 * (perf_counter() - inicio) / 30

    custo, derivada = grad_carrinho(pesos, iniciais)
    ajustados = otimiza_politica(pesos, iniciais)
    teste = jnp.zeros((64, 4)).at[:, 2].set(jnp.linspace(-0.15, 0.15, 64))
    teste = teste.at[:, 3].set(jnp.linspace(0.1, -0.1, 64))
    return {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "ml": {"peso_estimado": float(w), "gradientes_em_zero": exemplo.tolist()},
        "edo": {"erro_maximo_x": float(jnp.max(jnp.abs(x_rk4 - x_exato))),
                "omega_estimado": float(omega), "mse_inicial": float(perdas[0]),
                "mse_final": float(jnp.mean((oscilador(omega)[:, 0] - x_exato)**2))},
        "controle": {"mundos": 64, "estados_shape": list(estados.shape),
                     "recompensa_media_por_passo": -float(custo),
                     "gradiente_custo_politica": derivada.tolist(),
                     "custo_treino_apos_ajuste": float(custo_carrinho(ajustados, iniciais)),
                     "custo_teste_antes_ajuste": float(custo_carrinho(pesos, teste)),
                     "custo_teste_apos_ajuste": float(custo_carrinho(ajustados, teste)),
                     "primeira_chamada_ms": primeira_ms, "media_aquecida_ms": aquecida_ms},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x64", action="store_true", help="Usa precisão de 64 bits no laboratório.")
    args = parser.parse_args()
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    print(json.dumps(metricas(), indent=2, ensure_ascii=False))
