# Sensores incompletos: uma leitura, duas e uma GRU

Continuação do [benchmark PPO × SAC × TD3](../09-ppo-sac-td3/). O laboratório
reusa **o mesmo MJCF e a rotina de controle** do [episódio 8](../08-carrinho-pendulo/),
em vez de duplicar o modelo físico. Não há código que acione hardware.

## Execute

Em Python 3.13, a partir desta pasta, com o restante do repositório disponível:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python laboratorio.py --saida minha-execucao
```

Teste rápido da CLI (não reproduz as métricas publicadas):

```bash
python laboratorio.py --episodios 2 --coletas 12 --epochs 2 --seeds 11 \
    --perfis nominal ruido stress --saida smoke
```

Se extrair apenas esta pasta, faça checkout do código do episódio 8 e
defina `CARRINHO_LAB=/caminho/08-carrinho-pendulo`. Os arquivos
`resultados/episodios.csv` e `resultados/resumo.json` documentam uma execução.

## O que muda entre as quatro condições

Todas usam o **mesmo ganho LQR**, calculado por linearização em torno do
pêndulo de pé, com força limitada a ±15 N. O que muda é de onde vêm as
velocidades que entram na lei de controle:

1. **Referência completa:** recebe a posição, o ângulo e as duas velocidades
   reais do simulador. No perfil ruidoso, posição e ângulo sofrem o mesmo ruído
   dos outros métodos, mas as velocidades ainda são privilegiadas.
2. **Uma leitura:** recebe posição e ângulo; preenche as velocidades com zero.
   É uma ablação sem memória, **não** o melhor controlador sem memória possível.
3. **Duas leituras:** usa diferença para trás, com período de 10 ms. A diferença
   angular é envolvida em [−π, π) para não confundir a passagem pela fronteira
   com uma rotação de 2π. No primeiro passo ambas as velocidades valem zero,
   o que é verdade por construção no reset.
4. **GRU causal:** entrada [posição, ângulo, diferença de posição, diferença
   angular], com as diferenças já divididas pelo período. A saída estima as
   duas velocidades. A GRU tem 24 unidades ocultas e reinicia a memória a
   cada episódio. Os únicos valores provenientes do estado oculto são os
   **alvos** de treino (velocidades), nunca entradas da rede durante avaliação.

Com ruído independente de desvio padrão σ em cada leitura, a diferença de
duas amostras adiciona à estimativa uma parcela de ruído com desvio padrão
√2σ/Δt. Com Δt = 10 ms, σx = 5 mm e σθ = 4 mrad, a parcela é de cerca
de 0,707 m/s e 0,566 rad/s. A aproximação angular supõe que não ocorra
ambiguidade na diferença circular. Uma GRU pode explorar mais de duas
medidas anteriores; isso não garante desempenho fora das condições treinadas.

## Protocolo e limites

- 300 sequências de treino de 80 passos por inicialização da GRU, coletadas
  com LQR privilegiado mais força aleatória. O ruído das observações varia
  durante a coleta entre sequências. Treino supervisionado com MSE de
  velocidades normalizadas, Adam e 40 épocas; não se treina um agente de RL.
- Cada método inicia nos mesmos 30 resets por perfil. Nominal e ruidoso
  compartilham sementes 100000–100029, mesmas posições e ângulos iniciais.
  Stress usa 200000–200029, ângulos de módulo 0,75–1,25 rad. Os dois
  intervalos de condições são os mesmos de PPO × SAC × TD3.
- No perfil ruidoso, os quatro métodos recebem a mesma realização de ruído
  aditivo de sensores por semente e passo, enquanto o episódio durar. As
  trajetórias posteriores naturalmente diferem por efeito do controlador.
- A GRU é treinada com sementes 11, 23 e 37, distintas das de avaliação.
  As três referências determinísticas repetem os mesmos resultados físicos;
  não conte as repetições como 90 resets independentes. As três GRUs também
  são testadas nos mesmos 30 resets, não em 90 condições iniciais distintas.
- Controle a cada 10 ms (cinco subpassos MuJoCo de 2 ms), até 500 decisões.
  Contamos saída do trilho se |x| > 1,95 m, e valores inválidos à parte.
  Estabilização requer completar o horizonte e passar o último segundo
  inteiro em |x| < 0,2 m e |θ| < 0,05 rad.
- A latência inclui estimativa, inferência quando aplicável e força saturada,
  com aquecimento e um thread do Torch. Não inclui sensores, passo de física,
  comunicação ou latência ponta a ponta. Não é garantia de tempo real.
- Mesmo ganho, perturbações e simulador não significam equivalência ao robô
  real. Não comparamos com Kalman, observador de Luenberger ou outro filtro
  clássico, nem testamos generalização para outro tipo de ruído.

## Resultado da execução no Mac (CPU Apple Silicon)

O par de números na tabela é **estabilizações / saídas do trilho**, ambos
contados sobre 30 condições iniciais distintas por perfil. A mesma contagem
se repetiu nas três inicializações de treino da GRU.

| Perfil | Referência completa | Uma leitura | Duas leituras | GRU |
| --- | ---: | ---: | ---: | ---: |
| Nominal, sem ruído | 30 / 0 | 0 / 10 | 30 / 0 | 30 / 0 |
| Nominal, com ruído | 30 / 0 | 0 / 10 | 13 / 5 | 30 / 0 |
| Stress angular, sem ruído | 0 / 30 | 0 / 30 | 0 / 30 | 0 / 30 |

Sob ruído, o p95 por repetição variou de 4,33 a 7,29 µs para a referência,
8,33 a 16,50 µs para uma leitura, 10,84 a 19,96 µs para duas e 110,06
a 175,31 µs para a GRU. Das 356.101 medições nos três perfis, duas superaram
10 ms (14,44 ms com duas leituras e 20,24 ms com a GRU, ambas no perfil
ruidoso). São observações do equipamento e da carga daquela execução;
não atribuímos a causa dos picos nem garantimos prazos futuros.

**O que aprendemos:** sem ruído, duas leituras foram suficientes no
cenário nominal. Com o ruído usado no treino e na avaliação, a GRU
recuperou o resultado da referência, com maior custo computacional.
Já no stress angular, nem o LQR com velocidades verdadeiras estabilizou.
Portanto o experimento não sustenta atribuir essa falha à falta de memória
ou prometer que a GRU a resolveria.
