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

<!-- publicacoes-inicio -->
## No LinkedIn

| Parte | Artigo com vídeos | Post |
| --- | --- | --- |
| 1/4 | [Do modelo ao equilíbrio](https://www.linkedin.com/pulse/rob%25C3%25B3tica-com-rodas-14-do-modelo-mjcf-ao-equil%25C3%25ADbrio-santos-daltro-u5pae/) | [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7532835026812612609/) |
| 2/4 | [Gymnasium, MuJoCo Warp e PPO](https://www.linkedin.com/pulse/rob%25C3%25B3tica-com-rodas-24-gymnasium-mujoco-warp-e-ppo-santos-daltro-8dd3e/) | [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7532836670904389632/) |
| 3/4 | [Robustez e sim-to-real](https://www.linkedin.com/pulse/rob%25C3%25B3tica-com-rodas-34-robustez-controle-e-sim-to-real-santos-daltro-gtb0e/) | [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7532836759064334336/) |
| 4/4 | [PID, LQR, MPC e PPO](https://www.linkedin.com/pulse/rob%25C3%25B3tica-com-rodas-44-pid-lqr-mpc-e-ppo-mesmo-santos-daltro-cfh7e/) | [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7532836924735049728/) |

<!-- publicacoes-fim -->

## Testes locais

Use Python 3.13. A instalação inicial precisa de rede; os testes de CPU não baixam datasets. O caminho opcional em GPU exige NVIDIA/CUDA e dependências descritas no episódio 4.

```bash
cd robotica-com-rodas
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python validar.py
```

**Validação local:** 44 testes em nove pastas no Mac Apple Silicon com Python 3.13.5 (CPU). O roteiro MJWarp/CUDA não foi executado e o episódio 7 não aciona hardware.

Cada laboratório traz outras experiências no seu README. Execute os comandos a partir da pasta indicada. Tempos medidos dependem do computador; os testes de regressão não prometem um prazo de execução em hardware real.

## Laboratório complementar

[PPO × SAC × TD3 no carrinho-pêndulo](09-ppo-sac-td3/): 15 treinos com o mesmo orçamento de interações; avaliação com sementes separadas, esforço, saídas de trilho e medição do prazo de 10 ms. O laboratório tem sua própria instalação e seus 9 testes.

[JAX na prática](10-jax/): gradientes por exemplo, integração de EDOs e rollouts diferenciáveis em lote no carrinho-pêndulo. Inclui comparação de gradientes com PyTorch.

[Sensores incompletos e memória](11-sensores-memoria/): mesmo LQR, quatro fontes de informação e avaliação pareada no MuJoCo. [Artigo](https://www.linkedin.com/pulse/o-rob%C3%B4-v%C3%AA-posi%C3%A7%C3%A3o-mas-n%C3%A3o-velocidade-duas-leituras-ou-santos-daltro-zpwdf/) · [Post](https://lnkd.in/p/dMXWNHUZ).

[NVIDIA Warp na prática](12-nvidia-warp/): primeiro kernel, simulação em lote e validação numérica em CPU, com caminho CUDA opcional.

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
