# Ep. 5 · PPO do zero em PyTorch

![Coleta, cálculo de vantagem e atualização da política](ppo.svg)

O ator escolhe ações contínuas; o crítico estima o valor de cada observação. No PPO, a política coleta experiências, fixa a log-probabilidade antiga e então atualiza seus parâmetros em várias épocas sobre aquele lote. O algoritmo tem mais peças do que chamar `.backward()`: perder a observação final ou comparar densidades de ações diferentes já basta para treinar com alvos errados.

## Laboratório reproduzível

```sh
python -m pip install 'gymnasium[mujoco]==1.2.2' mujoco==3.3.7 torch==2.9.1
cd 05-ppo
python -m unittest -v
python ppo.py --updates 45 --worlds 4 --rollout 256
python ppo.py --env WheelBiped-v0 --updates 1 --worlds 2 --rollout 32 --horizon 100 --eval-episodes 2
```

O ambiente padrão é o pêndulo invertido, com horizonte **configurado** de 500 decisões. O bípede verifica o caminho de coleta, otimização e avaliação, sem qualquer promessa de política treinada. Os quatro mundos de CPU são ambientes individuais percorridos em série. Eles formam um lote, não quatro processos.

## 1. Ação contínua e probabilidade

A rede emite a média de uma Gaussiana e aprende o desvio padrão. A variável latente `z` é transformada por `tanh` e escalada para o intervalo do atuador. `log_prob` soma as dimensões e desconta o log do Jacobiano da transformação. O lote guarda o mesmo `z` para a política antiga e a nova. Como a transformação é a mesma, o Jacobiano cancela na razão, mas as densidades isoladas continuam corretas. A amostra é estocástica no treino; na avaliação usamos a transformação da média.

## 2. GAE respeita os dois sinais de fim

```text
δ[t] = r[t] + γ (1 − terminated[t]) V(obs_final[t]) − V(obs[t])
A[t] = δ[t] + γ λ (1 − (terminated[t] ou truncated[t])) A[t+1]
target[t] = A[t] + V(obs[t])
```

Um terminal da tarefa zera o valor futuro. Um limite externo usa a observação final para a estimativa futura, mas interrompe a recursão da vantagem para não trazer experiências do episódio seguinte. O código avalia `obs_final` **antes** de reiniciar cada ambiente. Reporta retorno bruto na avaliação, não o alvo de valor com bootstrap. Referência: [Handling Time Limits, Gymnasium](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).

## 3. Clipping com os dois sinais

```text
razão = exp(logp_novo − logp_antigo)
objetivo = min(razão × vantagem, clip(razão, 0.8, 1.2) × vantagem)
loss = − média(objetivo) + 0.5 × MSE(valor, target)
```

Com vantagem positiva, o corte remove o benefício de continuar a aumentar a razão acima de 1,2. Com vantagem negativa, remove o benefício de continuar a diminuir abaixo de 0,8. Razões ainda podem sair dessa faixa; não é limite duro para a atualização. A implementação inclui Adam, normalização de vantagens e limite da norma do gradiente. Não inclui bônus de entropia, taxa adaptada por KL, política recorrente, checkpoint ou treino GPU distribuído. Referência: [paper do PPO](https://arxiv.org/abs/1707.06347) e [paper do GAE](https://arxiv.org/abs/1506.02438).

## O que saiu no Mac

Mac Apple Silicon, CPU; PyTorch 2.9.1, Gymnasium 1.2.2, MuJoCo 3.3.7. Foram 46.080 interações (45 atualizações × 4 mundos × 256 passos), com semente de treino 42 e 10 episódios de avaliação nas sementes 100042–100051. [JSON da execução](resultado-pendulo.json).

| Política | Retorno médio | Duração média | Terminados / truncados |
|---|---:|---:|---:|
| Ações aleatórias | 4,70 | 5,7 | 10 / 0 |
| PPO | 187,30 | 188,3 | 10 / 0 |

O pêndulo permaneceu mais tempo em pé, mas nenhum dos 10 episódios atingiu o limite. É uma demonstração em uma semente de treino, sem conclusão de benchmark. Antes de comparar agentes, use várias sementes de treino e fixe previamente os orçamentos e o conjunto de avaliação.
