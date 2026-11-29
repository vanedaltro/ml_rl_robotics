"""Sugestões didáticas de referência para três cenários civis, não um certificador."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Cenario:
    nome: str
    modelo_local_util: bool
    restricoes: bool
    contato_variavel: bool
    simulador: bool


def escolher(c):
    if c.modelo_local_util and c.restricoes:
        primeira = "MPC se o pior tempo de cálculo couber; LQR/PD como referência"
    elif c.modelo_local_util:
        primeira = "LQR perto do equilíbrio; PID/PD como referência"
    else:
        primeira = "PID/PD como referência para as malhas internas"
    avaliar_rl = c.contato_variavel and c.simulador
    return primeira, avaliar_rl


def exemplos():
    return [
        Cenario("Servo didático de bancada", False, False, False, False),
        Cenario("Carrinho autobalanceável perto da vertical", True, False, False, True),
        Cenario("Robô de inspeção em piso irregular", True, True, True, True),
    ]


if __name__ == "__main__":
    for caso in exemplos():
        base, rl = escolher(caso)
        print(f"{caso.nome}: {base}.")
        if rl:
            print("  Avalie RL em simulação e compare com a referência nas mesmas condições.")
