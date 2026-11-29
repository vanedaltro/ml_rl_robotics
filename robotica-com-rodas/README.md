# Robótica com rodas: do MJCF ao controle

Série de Vânia Daltro sobre modelagem, controle clássico e aprendizado por reforço. São oito episódios numerados, um trailer e quatro extras. O último episódio usa um **carrinho-pêndulo**, uma planta diferente do bípede com rodas dos primeiros capítulos.

Os laboratórios 1–7 foram escritos a partir dos conceitos apresentados nos vídeos. Eles não reproduzem necessariamente a implementação, os ganhos ou os números mostrados nas animações. O episódio 8 adapta o código fornecido junto com seu vídeo e distingue os resultados originais dos ensaios refeitos. Não houve teste em um robô físico. Os vídeos ficam no LinkedIn, fora do Git.

## Índice

| Material | Laboratório | O que verificar |
| --- | --- | --- |
| Trailer | [Visão geral](#do-modelo-ao-controle) | O percurso da modelagem à avaliação |
| 01 · O robô em MJCF | [Modelagem](01-mjcf/) | Graus de liberdade, sensores, atuadores e subpassos |
| 02 · Equilíbrio | [PD e LQR](02-equilibrio/) | Estado, saturação e região de operação |
| 03 · Um ambiente Gymnasium | [Gymnasium](03-gymnasium/) | Ações, observações, recompensa e fim de episódio |
| 04 · Milhares de mundos | [MuJoCo Warp](04-mjwarp/) | Referência CPU e caminho CUDA opcional |
| 05 · PPO do zero | [PPO em PyTorch](05-ppo/) | GAE, razão de probabilidades e clipping |
| 06 · Da simulação ao real | [Robustez em simulação](06-sim2real/) | Cenários congelados e estresse fora do ajuste |
| 07 · A política no laço de controle | [Replay e sim-to-sim](07-deploy/) | Ordem dos dados, prazo e bloqueio de comando inválido |
| Extra · Qual simulador usar? | [Extras](extras/) | MuJoCo, Warp e Isaac Lab |
| Extra · PID versus LQR | [Extras](extras/) | Comparação na mesma planta |
| Extra · Qual controlador usar? | [Extras](extras/) | Modelo, contato, restrições e dados |
| Extra · Modelo aprendido + LQR/MPC | [Extras](extras/) | Melhora de previsão versus qualidade de controle |
| 08 · Um pêndulo, quatro controladores | [PID, LQR, MPC e PPO](08-carrinho-pendulo/) | Ângulo, tempo por decisão e robustez |

## Testes locais

Use Python 3.13. A instalação inicial precisa de rede; os testes de CPU não baixam datasets. O caminho opcional em GPU exige NVIDIA/CUDA e dependências descritas no episódio 4.

```bash
cd robotica-com-rodas
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python validar.py
```

Cada laboratório traz outras experiências no seu README. Execute os comandos a partir da pasta indicada. Tempos medidos dependem do computador; os testes de regressão não prometem um prazo de execução em hardware real.

## Do modelo ao controle

```text
MJCF (corpos, juntas, sensores e atuadores)
  └── MuJoCo (física)
       ├── PD / LQR (referências locais)
       ├── Gymnasium (observação, ação, recompensa e fim)
       │    └── PPO (aprender uma política com trajetórias)
       └── Simulação em lote (CPU para referência; Warp/CUDA opcional)
                 ↓
       Avaliação separada: sementes, perturbações, latência e falhas
                 ↓
       Replay e integração em simulação, antes de considerar hardware
```

Para separar motor físico e contrato de RL em um exemplo menor, veja o [tutorial de Gymnasium e MuJoCo](../rl-em-5-minutos/bonus-mujoco-gymnasium/). Para teoria, consulte a [referência MJCF](https://mujoco.readthedocs.io/en/stable/XMLreference.html), o [guia do Gymnasium](https://gymnasium.farama.org/index.html) e o [artigo original do PPO](https://arxiv.org/abs/1707.06347).
