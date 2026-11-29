# Ep. 3 | Do simulador ao ambiente Gymnasium

MuJoCo calcula o movimento. [WheelBipedEnv](../base/wheel_env.py) define o que o
agente observa, quais ações aceita e o que conta como sucesso ou falha. À taxa de
50 Hz, 1.000 decisões correspondem a 20 s de simulação.

```mermaid
flowchart LR
    P["Política"] -->|"6 ações em [-1, 1]"| E["WheelBiped-v0"]
    E -->|"10 × 2 ms"| M["MuJoCo"]
    M -->|"estado atualizado"| E
    E -->|"24 observações, recompensa e sinais de fim"| P
    T["TimeLimit"] -->|"truncated quando o prazo chega"| E
```

| Observação | Quantidade | Origem |
|---|---:|---|
| Gravidade projetada | 3 | quaternion da IMU |
| Taxa da base | 3 | giro da IMU |
| Posições de quadris e joelhos | 4 | encoders |
| Velocidade das juntas × 0,1 | 6 | encoders |
| Comando velocidade/giro | 2 | objetivo da tarefa |
| Última ação aplicada | 6 | memória do controlador |

A ação tem 6 componentes em `[-1,1]`: quatro ângulos-alvo das pernas e duas
velocidades-alvo das rodas, escalados dentro do ambiente. A função de recompensa
premia postura, velocidade e giro; penaliza desvio de altura, torque, movimento
brusco e queda. Sensores entram na política; a velocidade linear real do mundo
é reservada à recompensa simulada. Os termos estão em `info["reward_terms"]`.

```python
from wheel_env import make_env

env = make_env()
try:
    obs, info = env.reset(seed=42)
    env.action_space.seed(42)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, info = env.reset()
finally:
    env.close()
```

A queda é `terminated=True` (quando ocorre, o alvo TD não inclui valor futuro).
O relógio externo do wrapper `TimeLimit` é `truncated=True`; faça reset, mas calcule o
valor futuro usando a observação final antes do reset, se não houve estado terminal.
Os dois sinais podem ser verdadeiros no mesmo passo.

## Rodar

Na raiz `robotica-com-rodas`:

```bash
PYTHONPATH=base python 03-gymnasium/demo.py
PYTHONPATH=base python -m unittest discover -v -s 03-gymnasium
```

**Verificado em CPU:** `check_env` passou, além de cinco testes do laboratório.
Com ação nula e o robô em pé, o prazo artificial de 5 decisões causou truncamento
aos 0,10 s, sem queda. Partindo inclinado em 0,25 rad e com prazo maior, a queda
ocorreu em 19 decisões (0,38 s), sem truncamento. Não é avaliação de uma política treinada.

Referência: [Gymnasium: limites de tempo](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
