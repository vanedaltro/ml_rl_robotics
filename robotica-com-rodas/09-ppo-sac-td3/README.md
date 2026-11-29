# PPO × SAC × TD3: carrinho-pêndulo a 100 Hz

Benchmark didático, em CPU, com a mesma física do [episódio 8](../08-carrinho-pendulo/), mas com novos agentes, distribuição inicial, sementes e avaliação. O protocolo não compara diretamente os resultados novos com a antiga grade de seis ângulos.

[Artigo no LinkedIn](https://www.linkedin.com/pulse/ppo-sac-td3-tr%C3%AAs-agentes-um-carrinho-p%C3%AAndulo-e-10-ms-santos-daltro-28wce/) · [Post no LinkedIn](https://www.linkedin.com/feed/update/urn:li:ugcPost:7532852613302648832/)

![Protocolo do benchmark: cinco subpassos de 2 ms, três políticas e avaliação separada](ilustracoes/01-protocolo.png)

## Reproduzir

Use Python 3.13.5. Os exemplos rodam sem janela gráfica e usam PyTorch via Stable-Baselines3.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py train --out runs
python benchmark.py eval --out runs
python graficos.py runs ilustracoes
```

Para testar o pipeline sem esperar o treinamento completo:

```bash
python benchmark.py train --seeds 11 --budget 512 --out runs/smoke
python benchmark.py eval --seeds 11 --episodes 2 --latency-samples 100 --out runs/smoke
python graficos.py runs/smoke runs/smoke/figuras
```

Não compare a latência durante treinamento concorrente. Os três treinos da execução registrada foram disparados em processos separados, um processo por algoritmo. Para repetir exatamente a organização, rode `train --algorithm PPO`, `train --algorithm SAC` e `train --algorithm TD3` com o mesmo `--out`. Depois que todos terminarem, rode `eval` sozinho. Use apenas checkpoints próprios/confiáveis com o carregador do SB3.

## Protocolo

- Ação de `[-1, 1]` convertida para força de ±15 N. Observação: posição, seno e cosseno do ângulo, velocidade linear e angular, com escalas fixas. Cinco passos físicos de 2 ms por decisão.
- 32.768 chamadas físicas de controle para treinar cada agente, cinco sementes por método (11, 23, 37, 41 e 53). Uma instância em CPU por treino. Mesma largura nominal das MLPs (duas camadas de 64); número de estimadores e atualizações varia. PPO usa 512 decisões por rollout, 10 épocas e minilotes de 64. SAC e TD3 usam replay, com uma atualização por quatro interações após 1.024 decisões de aquecimento, minilotes de 64 e buffer de 32.768. TD3 adiciona ruído gaussiano de exploração com σ = 0,1 à ação normalizada; SAC ajusta o peso de entropia automaticamente. Isso iguala coleta, não computação e nem qualidade do ajuste.
- Treino inicial: |θ| ≤ 0,65 rad e |x| ≤ 0,25 m. Teste nominal: mesma distribuição, sementes 100000–100029. Estresse: |θ| entre 0,75 e 1,25 rad, ambos os sinais, |x| ≤ 0,40 m; sementes 200000–200029. Mesmos estados iniciais em todos os checkpoints para cada semente de teste. Velocidades iniciais nulas; sem variação de massa ou atraso e sem iniciar pendurado a 180°. Não selecionamos semente, nem ajustamos modelos usando esses resultados.
- Episódios de até 500 decisões (5 s). Saída de trilho significa |x| > 1,95 m e encerra o episódio; atingir o horizonte não é falha. Para estabilizar, o carrinho precisa sobreviver até o horizonte com |θ| < 0,05 rad e |x| < 0,20 m no último segundo. Inclinar não encerra o episódio: o controlador pode se recuperar.
- Retorno é a soma não descontada da recompensa do ambiente, com penalidade de 10 para saída de trilho. Força RMS por episódio é a raiz da média de F² ao longo das decisões; o relatório destaca apenas episódios de duração completa, com o denominador em separado. Não é energia, e sobreviver com pouca força não implica estabilizar. Os dados conservam também a variação total da força.
- Latência de 5.000 chamadas determinísticas por checkpoint, após 256 aquecimentos, em blocos de 100 com ordem permutada, mesmas observações para todos. Cronômetro inclui chamada Python `predict`, conversão de entrada do SB3 e saturação/escala da força. Não inclui sensores, física, comunicação com motor ou carga concorrente controlada. Não injeta atrasos no simulador nem certifica 100 Hz em produção.

## Arquivos

- `benchmark.py`: ambiente, treinos com orçamento exato e avaliação.
- `test_benchmark.py`: testes do contrato Gymnasium, reinício, relógio físico, força, fim versus truncamento, saídas e recarga dos três algoritmos.
- `graficos.py`: figuras e resumo a partir dos dados.
- `resultados/`: episódios individuais, latência por checkpoint, amostras brutas compactadas e metadados. Para regenerar as figuras originais: `python graficos.py resultados ilustracoes`.
- `artigo.md`: texto técnico com interpretação dos resultados. Veja `ilustracoes/` para as imagens originais.

![Distribuição por semente de retorno, saídas de trilho, esforço e latência](ilustracoes/02-resultados.png)

## Referências

[PPO: Schulman et al.](https://arxiv.org/abs/1707.06347) · [SAC: Haarnoja et al.](https://arxiv.org/abs/1801.01290) · [TD3: Fujimoto et al.](https://arxiv.org/abs/1802.09477) · [Stable-Baselines3 v2.7.1](https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/algos.html)
