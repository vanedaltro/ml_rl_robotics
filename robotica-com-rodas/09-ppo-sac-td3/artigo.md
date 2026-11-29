# PPO × SAC × TD3: três agentes, um carrinho-pêndulo e 10 ms para decidir

No [episódio anterior](https://www.linkedin.com/feed/update/urn:li:ugcPost:7532836924735049728/), o MPC acertou 6 de 6 condições iniciais. Mas, naquela configuração, passou de 10 ms em todas as decisões. O PPO do episódio acertou 5 de 6 e calculou ações bem mais rápido. Isso deixou duas perguntas: quanto cada agente consegue aprender se todos recebem o mesmo orçamento de interações? E o que acontece quando o ângulo inicial sai da faixa usada no treino?

Retomei o mesmo modelo físico do MuJoCo e treinei **PPO, SAC e TD3 do zero**, com cinco sementes por algoritmo. É um experimento diferente do anterior: outro treino, outros estados iniciais e outra forma de medir a latência. O MPC entra como motivação, não como um quarto competidor nesta rodada.

![Diagrama: carrinho-pêndulo, três algoritmos e quatro medidas de teste](ilustracoes/01-protocolo.png)

## 1. O que muda entre os três algoritmos?

**PPO: aprende com trajetórias recentes.** A política coleta um lote, calcula vantagens (o quanto a ação saiu melhor ou pior que a referência do crítico) e faz várias passagens sobre aquele lote. O clipping reduz o incentivo de ir longe demais de uma vez no objetivo. Depois o lote dá lugar a trajetórias novas. [Paper de PPO](https://arxiv.org/abs/1707.06347)

**SAC: revisita experiências e valoriza exploração.** Guarda transições em um buffer de replay e volta a usá-las em diferentes atualizações. No treino, a política estocástica ganha um incentivo de entropia para não se tornar previsível cedo demais. No teste aqui, a ação é determinística. [Paper de SAC](https://arxiv.org/abs/1801.01290)

**TD3: revisita experiências e atualiza o ator com menos frequência.** Usa dois críticos e o menor valor dos dois no alvo para conter a superestimação. Também suaviza a ação no alvo com um pequeno ruído e atrasa a atualização do ator em relação às dos críticos. Esse ruído no alvo não é o mesmo que o ruído de exploração aplicado ao carrinho durante a coleta. [Paper de TD3](https://arxiv.org/abs/1802.09477)

Na inferência, o controle usa o **ator** de cada método. O crítico ajuda a treinar, mas não precisa avaliar a ação a cada ciclo. A quantização ou a exportação para outro motor de inferência não fazem parte desta medição.

## 2. Como deixei o teste comparável

A política recebe cinco números: posição, seno e cosseno do ângulo, e duas velocidades, com escalas fixas. A resposta é uma força de −15 N a +15 N. O simulador integra cinco vezes a cada decisão: **5 × 2 ms = 10 ms**. Cada episódio tem até 500 decisões, ou 5 segundos de tempo simulado.

Foram **32.768 interações exatas por treino**, com as sementes 11, 23, 37, 41 e 53 para os três métodos. No PPO, o valor é múltiplo do tamanho do rollout (512); em SAC e TD3, contamos as decisões físicas, inclusive as do aquecimento. A arquitetura dos atores tem duas camadas de 64 unidades, mas os algoritmos têm objetivos, críticos e quantidades de atualizações diferentes. A comparação iguala experiência coletada, não FLOPs, tempo de treino ou esforço de ajuste.

Usei **30 condições iniciais nominais** por checkpoint, com ângulo até aproximadamente ±37°, e **30 condições de estresse**, com magnitude entre aproximadamente 43° e 72°, dos dois lados. O nominal tem a mesma distribuição inicial do treino, mas sementes novas. O estresse muda tanto o ângulo quanto o intervalo da posição inicial. As 60 condições são idênticas entre todos os checkpoints: ninguém escolhe uma semente mais fácil. Não usei o teste para reajustar os modelos. Esta rodada estuda recuperação da inclinação, não swing-up partindo de 180°.

## 3. O que medi além da recompensa

- **Retorno:** soma das recompensas do episódio, com penalidade de saída do trilho. Favorece manter a haste em pé sem se afastar do centro. Como um episódio encerrado cedo deixa de acumular recompensa, a taxa de falha precisa ser lida junto.
- **Queda operacional:** saída do trilho, |x| > 1,95 m. É a falha que encerra o episódio no simulador. A haste pode inclinar e voltar; isso não é contado como queda. Reportei também **estabilização**: carrinho e haste dentro da faixa durante todo o último segundo.
- **Esforço:** força RMS, ou raiz da média de F², em newtons. Comparo o valor apenas nos episódios que completaram os 5 s para não confundir desligar cedo com economizar esforço. Isso deixa um viés de sobrevivência; leia os números com a contagem de episódios completos. Força RMS não é energia.
- **Latência:** tempo de pedir ao ator uma ação determinística e convertê-la em força. Cronometrei 5.000 chamadas por checkpoint, em CPU, após aquecimento. p99 indica o valor abaixo do qual ficaram aproximadamente 99% das medições. Também contei quantas passaram de 10 ms. O cronômetro não inclui física, sensores ou acionamento do motor.

## 4. O que aconteceu no Mac

**Desempenho de controle.** Cada linha reúne 150 episódios: 30 condições iniciais × 5 sementes de treino. O desvio-padrão é entre as cinco médias, não entre 150 treinos independentes.

| Método | Teste | Retorno médio ± DP | Saídas do trilho | Completos | Força RMS |
| --- | --- | ---: | ---: | ---: | ---: |
| PPO | Nominal | 112,2 ± 74,6 | 41/150 | 109 | 7,21 N |
| PPO | Estresse | 107,1 ± 96,2 | 47/150 | 103 | 7,55 N |
| SAC | Nominal | 124,9 ± 44,2 | 116/150 | 34 | 5,66 N |
| SAC | Estresse | 82,2 ± 31,4 | 106/150 | 44 | 5,55 N |
| TD3 | Nominal | 73,9 ± 20,2 | 148/150 | 2 | 8,79 N |
| TD3 | Estresse | 39,9 ± 8,7 | 150/150 | 0 | s/d |

**Latência da ação.** p50 e p99 são as medianas dos respectivos percentis dos cinco checkpoints. O máximo e a contagem acima do prazo usam todas as chamadas medidas.

| Método | p50 (µs) | p99 (µs) | Maior medição (µs) | Acima de 10 ms |
| --- | ---: | ---: | ---: | ---: |
| PPO | 68,4 | 146,0 | 466,8 | 0/25.000 |
| SAC | 95,8 | 193,3 | 768,1 | 0/25.000 |
| TD3 | 73,6 | 153,4 | 504,2 | 0/25.000 |

![Gráficos: retorno, percentual de saídas, força RMS e p99 por semente de treino](ilustracoes/02-resultados.png)

**SAC teve o maior retorno nominal; PPO saiu do trilho bem menos.** É possível acumular boa recompensa enquanto a haste está em pé e mesmo assim sair do trilho depois. A recompensa média, sozinha, teria mudado minha escolha. No estresse, PPO teve menos saídas e maior retorno médio nesta rodada, mas a dispersão entre sementes foi grande. TD3 não completou um único episódio de estresse; seu esforço nessa coluna fica sem dado, não vira zero.

**Nenhum dos três estabilizou de acordo com o critério final:** 0 de 900 episódios. Parte das políticas ficou os 5 s dentro do trilho, mas sem manter a haste quase vertical e o carrinho perto do centro por todo o último segundo. SAC usou menos força entre os sobreviventes do nominal, mas foram só 34 de 150 episódios, contra 109 de 150 no PPO. Esse número não comprova que SAC use menos energia ou seja melhor para o sistema.

**O cálculo da ação foi rápido nos três.** Zero de 75.000 chamadas isoladas passou de 10 ms; o maior tempo observado ficou abaixo de 0,8 ms. Isso contrasta com o custo de replanejar no MPC anterior, mas não transforma inferência rápida em controle acertado, nem mede o prazo real do hardware com o sistema inteiro rodando.

## 5. Como rodar

Use Python 3.13 em um ambiente virtual. O código usa [Stable-Baselines3 2.7.1](https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/algos.html), que implementa os algoritmos sobre PyTorch. O pacote inclui o modelo MJCF do episódio anterior, testes, CSV por episódio e amostras brutas de latência.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py train --out runs
python benchmark.py eval --out runs
python graficos.py runs ilustracoes
```

O coração da avaliação cabe em poucas linhas. A política calcula a ação; o simulador decide como o mundo responde:

```python
obs, info = env.reset(seed=100_007)  # semente de teste
while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

A distinção da API é importante: `terminated` sinaliza a saída do trilho (ou um estado inválido); `truncated` indica que os 5 segundos acabaram. O código registra isso separadamente.

## 6. O que eu mediria antes de escolher um controlador

Eu olharia primeiro para **falhas no estresse e estabilidade final**, não para quem ganhou por alguns pontos de recompensa. Em seguida, repetiria o experimento com mais sementes e orçamentos para comparar eficiência amostral ao longo do aprendizado. Por fim, levaria a política selecionada para o computador alvo e cronometraria o laço completo: ler sensores, calcular, comunicar e aplicar a força. Só esse teste começa a responder se o controlador cabe nos 10 ms do sistema real.

O benchmark é reproduzível, mas é um laboratório pequeno: uma física, uma configuração por método, cinco sementes e nenhum robô real. A conclusão vale para **esta configuração**, não para todos os problemas de robótica.
