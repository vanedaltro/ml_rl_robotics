# Episódio 8: carrinho-pêndulo com PID, LQR, MPC e PPO

O mesmo modelo MJCF, quatro maneiras de comandar a força horizontal. O episódio fecha a série com um caso pequeno o bastante para inspecionar cada etapa: a física, a observação, a decisão e o tempo gasto calculando a próxima força.

![Diagrama do laço de controle: estado, força e cinco subpassos de física](fluxo.svg)

## Reproduza em CPU

Use Python 3.13 em um ambiente virtual. A instalação leva algum tempo na primeira vez por causa do PyTorch.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python comparar.py --perfil rapido
python comparar.py --perfil amostra
```

| Perfil | Grade nominal (graus) | Duração por caso | MPC | Perturbações separadas (+15°) |
|---|---|---:|---|---|
| `rapido` | 0, −15, +15 | 3 s | 8 sequências, horizonte 0,2 s | massa/inércia ×1,5 e atraso 20 ms |
| `amostra` | 0, ±15, ±40, 180 | 8 s | 32 sequências, horizonte 0,6 s | massa/inércia ×1,5; atrasos 20, 40 e 70 ms |
| `completo` | −170 a +180, de 10 em 10 | 8 s | 256 sequências, horizonte 0,6 s | idem, mais 100 ms |

`--amostras`, `--horizonte` (decisões), `--seed`, `--controlador` e `--saida` permitem comparar configurações sem mudar o código. O perfil completo pode ser lento. Para avaliar somente atrasos e massa:

```bash
python robustez_extra.py --amostras 32
```

Cada teste usa `x=0` e velocidades iniciais nulas. Sucesso significa ficar no trilho durante toda a janela e manter **|θ| < 0,05 rad e |x| < 0,2 m** durante o último segundo simulado. Os ângulos são pontos amostrados, não uma prova de uma região contínua. O cálculo nominal do MPC continua usando a haste original no teste perturbado; LQR, PID e PPO também não são reajustados para o cenário. Atraso é uma fila artificial de comandos, não uma medição de latência de ponta a ponta.

## Como cada controlador decide

| Método | O que usa | Ideia central |
|---|---|---|
| PID em cascata | Estado medido e ganhos | A malha de posição sugere uma inclinação; o PID angular corrige o erro e limita a integral. |
| LQR | Dinâmica linearizada perto da vertical | Minimiza uma aproximação quadrática para erro de estado e esforço, com realimentação `u = -Kx`. A saturação e a dinâmica longe da vertical não entram na garantia linear. |
| MPC por amostragem (MPPI) | Modelo nominal não linear | Simula várias sequências, pondera pelo custo previsto, aplica a primeira força e replana. Mais amostras não garantem melhor controle se a decisão perder o prazo. |
| PPO | Política neural e checkpoint | Durante treino, coleta experiências e usa GAE e o objetivo cortado. Na avaliação, utiliza a média do ator, sem ruído de exploração, para mandar força. |

O modelo integra a física em **2 ms** e mantém a força constante por cinco subpassos: a política roda a **100 Hz** (um orçamento de 10 ms por decisão). O carrinho-pêndulo não é o bípede com rodas dos episódios anteriores: foi escolhido por permitir examinar de forma isolada os compromissos de controle e de computação.

Os arquivos registram mediana, p95, p99, máximo e fração acima de 10 ms. São tempos da decisão em CPU, sem leitura de sensores reais, integração da física, escalonamento de tempo real ou despacho do motor. Uma mediana abaixo de 10 ms não comprova tempo real. Estes testes são apenas em simulação.

## Código e dados

- `carrinho_pendulo.xml` e `comum.py`: modelo e laço de avaliação.
- `pid.py`, `lqr.py`, `mpc.py` e `ppo.py`: controladores.
- `ppo_carrinho.pt`: pesos fornecidos com o episódio, carregados em CPU apenas como tensores. O treinamento completo não é necessário para rodar a comparação.
- [Resultados originais do vídeo](referencia-video/): arquivos fornecidos, mantidos sem modificação. O protocolo original varreu apenas ângulos não negativos e usou outra convenção de amostragem/perturbação. O relatório do Mac deve ser lido separadamente.
- `test_carrinho.py`: checa o modelo, o passo de controle, o atraso, a massa/inércia, LQR/PID, MPPI e PPO.

Para treinar de novo (não sobrescreve o checkpoint fornecido):

```bash
python ppo.py --passos 2000000 --seed 0 --saida ppo_retreinado.pt
python comparar.py --perfil amostra --controlador PPO --checkpoint ppo_retreinado.pt
```

A atualização usa lotes completos (64×64 passos por padrão), portanto o total efetivo é arredondado para baixo. Repetir um lote com a mesma semente é um teste de execução, não prova de convergência nem identidade numérica entre computadores.

Para abrir o visualizador, use uma sessão gráfica. No macOS, o visualizador passivo do MuJoCo precisa do executável `mjpython` da mesma virtualenv:

```bash
mjpython ver.py ppo 180  # macOS
python ver.py lqr 20    # Linux com tela
```
