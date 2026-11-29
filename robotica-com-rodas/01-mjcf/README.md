# Ep. 1 | O robô em MJCF

Carregue um bípede com rodas didático, inspecione o estado e controle o equilíbrio
antes de ligar qualquer algoritmo de aprendizado. O [arquivo MJCF](../base/wheel_biped.xml)
explicita a árvore de corpos, as juntas, os motores, os sensores e a pose de reset.

```mermaid
flowchart TD
    A["Base livre: 7 números em qpos / 6 em qvel"] --> B["Quadril e joelho esquerdos"]
    A --> C["Quadril e joelho direitos"]
    B --> D["Roda esquerda"]
    C --> E["Roda direita"]
    A -.-> F["IMU: quaternion, giro e aceleração"]
    D -.-> G["Encoders e velocidades"]
    E -.-> G
```

A base fica a cerca de 0,35 m. As rodas têm raio de 0,06 m. Há seis juntas
controladas, quatro com servo de posição e duas com controle de velocidade.
Os comandos das pernas são alvos em radianos, os das rodas em rad/s; os limites
de torque ficam no XML, independentemente do tipo de comando.
Os **13 números de posição** incluem o quaternion, que ocupa quatro valores
para representar três graus de liberdade de rotação. A dimensão de velocidades
é 12. Unidade no XML é uma coisa: no Python, ângulos são lidos em radianos.

## Rodar

Na raiz `robotica-com-rodas`, após instalar as [dependências](../base/requirements.txt):

```bash
PYTHONPATH=base python 01-mjcf/demo.py
PYTHONPATH=base python -m unittest discover -v -s 01-mjcf
```

O laço real do laboratório, sem janela, é este:

```python
import mujoco
from wheel_biped import apply_action, load_model, pd_action, reset_model

model = load_model()                  # geometria, parâmetros, controles e sensores
data = mujoco.MjData(model)            # estado mutável de uma execução
reset_model(model, data, pitch=0.06)
for _ in range(250):
    apply_action(model, data, pd_action(model, data))
```

Uma decisão segura o comando por 10 subpassos de 2 ms: são 500 Hz de física,
mas 50 Hz de decisões. A política de referência usa posição e velocidade exatas
da base; é um diagnóstico de simulação, não um controlador pronto para o robô.

**Verificado em CPU:** com inclinação inicial de 0,06 rad, a ação nula passou do
limite de inclinação em 0,66 s. Na mesma largada, o PD completou 5 s sem queda
e terminou com 0,000516 rad. Isso descreve este cenário didático, não um ensaio
de hardware nem um limite geral de estabilidade. Três testes passaram.

**Exercício:** troque o sinal da correção de inclinação, sem mudar a física,
e observe o resultado. Depois mude somente a inclinação inicial com `--pitch`.

Referência: [MJCF](https://mujoco.readthedocs.io/en/stable/XMLreference.html).
