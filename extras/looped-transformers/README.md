# Looped Transformer em PyTorch: três saltos em um mapa

Uma tarefa pequena para separar **parâmetros únicos**, **aplicações do bloco** e **qualidade**. Não é uma reprodução de benchmark de LLM nem um treino de geração de texto.

## Problema

Cada exemplo tem um mapa aleatório f, com 10 destinos independentes, e um nó de partida x. A classe certa é f(f(f(x))). Os primeiros 10 tokens são os destinos f(0) a f(9), e o último é o nó de partida. Os embeddings de posição indicam a origem de cada aresta e distinguem a posição da consulta. O modelo classifica o destino usando apenas a representação final da consulta. A atenção é **bidirecional**, pois é uma tarefa de classificação e o mapa inteiro está disponível.

Por exemplo, partindo de 2, se f(2)=7, f(7)=1 e f(1)=4, a resposta é 4. Os modelos não recebem o caminho como supervisão intermediária.

## Executar

Python 3.12 recomendado. A execução registrada usa PyTorch 2.15.0+cpu; não precisa de GPU, conta externa ou dados baixados.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python looped_transformer.py --out resultados.json
```

Teste rápido, só para verificar o código:

```bash
python looped_transformer.py --steps 12 --test-size 256 --seeds 17 --out smoke.json
```

## Desenho do experimento

| Modelo | Aplicações no treino | Blocos com pesos próprios |
| --- | ---: | ---: |
| `single` | 1 | 1 |
| `loop` | 3 | 1 |
| `distinct` | 3 | 3 |

Cada variante recebe 650 lotes de 64 exemplos, com AdamW e a mesma taxa de aprendizado. Para uma dada semente, os lotes gerados são idênticos entre variantes. O teste tem 2.048 exemplos gerados por um RNG separado e é o mesmo para todos os braços. Os baselines sem treino são palpite uniforme, devolver a origem e devolver o destino após apenas um salto; os dois últimos capturam coincidências como ciclos. A medição de latência é uma passagem completa em CPU, batch 1, uma thread, usando 101 amostras depois de 10 de aquecimento. O teste compara orçamento de **dados** comum, não tempo de treino nem FLOPs iguais entre os três braços. A variante de três blocos distintos e a compartilhada têm a mesma forma de camada e o mesmo número de aplicações.

Em `loop`, avaliamos o mesmo checkpoint com 1 a 6 aplicações sem retreinar. K=3 foi o valor do treino; sair dessa profundidade muda a distribuição dos estados que o bloco recebe. No braço `distinct`, congelamos a pilha de três blocos e repetimos somente o segundo. Com amortecimento, cada subpasso é `h = h + (bloco(h) - h) / R`. O resultado é recalculado no estado de cada subpasso, não é só interpolação de duas saídas fixas. Este é um **análogo didático** que escala o incremento do bloco inteiro, não uma implementação exata do paper com checkpoints de LLM.

## Resultado registrado

| Modelo | Parâmetros | Acurácia média | p50 mediana por semente |
| --- | ---: | ---: | ---: |
| Uma aplicação, treino próprio | 9.610 | 38,17% | 0,128 ms |
| Três aplicações do mesmo bloco | 9.610 | 42,61% | 0,308 ms |
| Três blocos distintos | 26.698 | 52,99% | 0,307 ms |

O loop triplo ganhou 4,44 pontos percentuais sobre o modelo treinado com uma aplicação e perdeu 10,38 pontos para os três blocos distintos, economizando 64,0% dos parâmetros frente a estes. Ao forçar seis aplicações no mesmo modelo treinado com três, a média caiu para 38,26%. Na pilha congelada, repetir o segundo bloco duas vezes deu 47,97%; com amortecimento, 51,66%; nenhuma dessas opções superou a pilha original (52,99%). Não há prova de que o modelo aprendeu um salto por camada. O teste de sobreposição não encontrou combinação exata mapa+consulta em comum nos treinos registrados e no conjunto de teste.

## Ler os resultados

`resultados.json` inclui versões, configuração, três sementes, parâmetros, acurácia, p50/p95 e a varredura por profundidade. Compare **as mesmas sementes e exemplos**, não apenas o maior número de uma execução. Há somente uma tarefa sintética e um orçamento; os resultados não estabelecem superioridade universal. As diferenças de latência valem para o ambiente registrado; não medimos GPU, pico de memória, treinamento distribuído nem cache KV. Menos pesos únicos reduz memória dos pesos para o mesmo dtype, mas ativações de treino podem ainda crescer com o desenrolamento do loop.

Referências: [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872) e [Looped Transformers: Architecture, Training, and Inference](https://arxiv.org/abs/2611.35712v2).
