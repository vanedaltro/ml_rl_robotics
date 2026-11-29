# Extras: quatro decisões de engenharia

Os quatro vídeos extras têm laboratórios curtos para reproduzir no computador, sem depender de equipamento físico. O [episódio 8](../08-carrinho-pendulo/) retoma PID, LQR, MPC e PPO no mesmo carrinho-pêndulo.

## Como executar

Use o ambiente da [série](../), com NumPy, MuJoCo e PyTorch. Script e testes usam CPU. Os extras foram verificados com Python 3.13, NumPy 2.5.5, MuJoCo 3.3.7 e PyTorch 2.9.1.

```bash
cd robotica-com-rodas/extras
python simuladores.py
python simuladores.py --cuda --lote
python simuladores.py --visao
python pid_lqr.py
python escolher_controlador.py
python modelo_residual.py
python -m unittest discover -v
```

### 1. MuJoCo, MuJoCo Warp ou Isaac?

Primeiro verifique um mundo em [MuJoCo](https://mujoco.readthedocs.io/en/stable/programming/simulation.html). No laboratório, 50 passos de 10 ms com força constante de 1 N sobre 1 kg fazem o objeto alcançar 0,50 m/s. O deslocamento discreto é 0,1275 m. O teste usa posição e velocidade para verificar unidades e o relógio da integração.

Depois da referência CPU, avalie [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) se houver hardware compatível e a meta for simular em lote. Se o problema envolve câmeras e cenas complexas, avalie [Isaac Lab/Isaac Sim](https://isaac-sim.github.io/IsaacLab/main/). Os argumentos do programa descrevem requisitos hipotéticos: não detectam hardware, não executam Isaac e não medem velocidade de GPU. Antes de migrar, compare a mesma sequência de ações em CPU e no backend escolhido e registre tolerâncias, número de mundos, passos/s e memória.

### 2. PID ou LQR?

O [exemplo](pid_lqr.py) usa um sistema discreto massa-amortecimento de dois estados, posição e velocidade. PID reage ao erro e à velocidade; o termo integral para de acumular durante a saturação. LQR escolhe um ganho resolvendo Riccati para o modelo discreto e aplica `u = -K @ x`. Ambos recebem o mesmo limite de comando, a mesma condição inicial e a mesma referência. Neste teste de 8 segundos, o erro absoluto médio de posição foi 0,1744 no PID e 0,1441 no LQR. Não é uma classificação geral: os ganhos e pesos são didáticos e não foram otimizados em competição.

### 3. Qual controlador começar a testar?

O [seletor](escolher_controlador.py) é uma heurística transparente. Num servo de bancada, comece por uma referência PID/PD. Para um carrinho perto da vertical e com modelo local útil, teste LQR. Se o problema inclui restrições, experimente MPC se o pior tempo de cálculo couber no período. Para contato variável e um simulador representativo, RL é uma alternativa a comparar com a referência. Observe erro, esforço, violações de limites e comportamento sob perturbações. A decisão pode combinar camadas: um algoritmo de alto nível escolhe alvos; a malha interna executa a referência. Nenhuma recomendação certifica segurança ou desempenho num robô real.

### 4. Modelo aprendido + LQR/MPC

O [laboratório](modelo_residual.py) gera transições de uma planta sintética que responde mais lentamente do que o modelo nominal prevê. O PyTorch ajusta por mínimos quadrados um **residual linear** da transição a partir de 192 exemplos; usa outra semente para avaliar 256 transições, sem ruído e na mesma faixa de estados e ações. Isso demonstra a ideia de aprender a diferença sobre a física conhecida, sem exigir uma rede grande. Também roda LQR com a nova dinâmica e MPC de amostragem, que compara sequências finitas, aplica a primeira ação e planeja outra vez.

| Métrica | Modelo nominal | Modelo com residual |
| --- | ---: | ---: |
| RMSE de previsão de um passo | 0,035053 | ~0,000000 |
| Custo do LQR (menor é melhor) | 146,253 | 143,982 |
| Custo do MPC amostral (menor é melhor) | 184,190 | 192,534 |

O exemplo é deliberadamente pequeno: um modelo que prevê melhor não garantiu menor custo no MPC com horizonte e amostragem fixos. Os controladores foram comparados na mesma planta sintética; não houve validação com logs, hardware ou situações fora da faixa de treino. Antes de usar a técnica em projeto real, verifique previsão de vários passos, sensores, latência, saturação e desempenho em cenários separados.
