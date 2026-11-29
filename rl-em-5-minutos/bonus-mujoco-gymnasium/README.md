# Gymnasium e MuJoCo na prática: da física ao primeiro PPO

**Capítulo bônus após RL em 5 minutos.** A meta é conseguir abrir um ambiente pronto, entender o que acontece dentro de uma ação, criar um ambiente próprio e treinar uma política que possa ser avaliada e recarregada. Tudo roda em CPU; não é preciso ter robô, GPU ou janela para começar.

![Diagrama: agente, ambiente Gymnasium e quatro subpassos de física no MuJoCo](fluxo.svg)

## 1. Instalação e primeiro passo

No macOS ou Linux, na pasta deste tutorial, use Python 3.13:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python demo.py --env Hopper-v5 --seed 42
python demo.py --env Slider --seed 42
```

No PowerShell, ative com `.venv\Scripts\Activate.ps1`. As versões fixadas são a combinação testada, não uma exigência geral dessas bibliotecas.

**Gymnasium** dá o contrato da tarefa: observações, ações, recompensa e fim de episódio. **MuJoCo** integra a física. `Hopper-v5` já vem com os dois conectados. O primeiro demo usa ações aleatórias: é um teste de integração, não um treino de locomoção.

```python
import gymnasium as gym

env = gym.make("Hopper-v5")
try:
    obs, info = env.reset(seed=42)
    env.action_space.seed(42)   # seed separada para amostras aleatórias
    acao = env.action_space.sample()
    obs, recompensa, terminated, truncated, info = env.step(acao)
finally:
    env.close()
```

Em Hopper, a ação é contínua (`Box`), com três comandos normalizados. Não significa três valores de torque em N·m. Olhe o espaço, tipo, limites e ordem das observações do ambiente antes de plugar uma rede. Um estado interno da física pode conter mais informação que a observação entregue ao agente.

## 2. Dois jeitos de encerrar um episódio

- `terminated`: a tarefa chegou a um estado terminal, por exemplo o sucesso no alvo ou a falha definida pelo ambiente.
- `truncated`: um limite externo interrompeu a coleta, como o `TimeLimit`. Em geral o estado ainda teria valor futuro.

Faça reset quando **qualquer um** for verdadeiro. Ao montar o alvo de valor de uma tarefa contínua interrompida externamente, zere o termo futuro só em `terminated`:

```python
fim_do_episodio = terminated or truncated
alvo_td = recompensa + gamma * (not terminated) * valor_observacao_final
```

Se os dois sinais forem verdadeiros, o terminal prevalece para esse alvo. Um prazo intrínseco a um MDP de horizonte finito é outra situação: para manter a propriedade de Markov, o tempo restante precisa estar representado no estado. Em ambientes vetorizados com reset automático, o estado pós-reset pode aparecer no lugar do estado final. Use a informação de observação terminal da sua API; não calcule o alvo com a primeira observação do episódio seguinte. O `VecEnv` do SB3 usa uma interface diferente da API Gymnasium de um único ambiente. Veja [o guia de limites de tempo](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) e [a API VecEnv](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html).

## 3. Abra a caixa: MJCF, estado e frequência

Em [slider.xml](slider.xml), o `worldbody` define um corpo preso a um trilho, a junta `slide` dá um grau de liberdade, e `motor` aplica controle com limites. O `geom` do chão é ilustrativo: o carrinho está guiado pelo trilho; este laboratório não é treino de contato de pernas.

```python
import mujoco

model = mujoco.MjModel.from_xml_path("slider.xml")  # estrutura e parâmetros
data = mujoco.MjData(model)                         # estado da execução
data.ctrl[0] = 0.25
for _ in range(50):
    mujoco.mj_step(model, data)
print(data.time, data.qpos, data.qvel)
```

O passo de física é **10 ms**. Em [slider.py](slider.py), cada ação fica constante por quatro subpassos: o agente decide a cada **40 ms**, ou **25 Hz**. Alterar a taxa muda o problema: duração física do episódio, atraso de controle e até o horizonte do desconto. Um limite de 150 decisões equivale a 6 segundos simulados, não 150 passos de física. Ao alterar `qpos` após o reset, `mj_forward` atualiza campos derivados antes da primeira observação. Referências: [simulação no MuJoCo](https://mujoco.readthedocs.io/en/stable/programming/simulation.html) e [MJCF](https://mujoco.readthedocs.io/en/stable/XMLreference.html).

## 4. Crie um ambiente próprio e faça o teste sem RL

`SliderEnv` expõe a observação `[posição, velocidade, alvo]` e uma ação escalar em `[-1,1]` com shape `(1,)`. O alvo é sorteado no reset; para que a mesma decisão faça sentido em alvos diferentes, ele faz parte da observação. Só é sucesso chegar perto **e** com baixa velocidade. A recompensa penaliza erro, velocidade e esforço, com bônus de sucesso e penalidade ao ultrapassar a margem do trilho. `TimeLimit` fica fora da física, num wrapper.

Antes de treinar, rode o controlador PD de referência em [demo.py](demo.py). Se nem uma política simples move o carrinho na direção certa, confira sinal do motor, limites das ações, sequência de reset e intervalo de controle. `check_env` e os testes verificam contrato, sementes, subpassos, truncamento e um rollout em Hopper. O aviso sobre limites infinitos de observação do carrinho é esperado: o código não finge conhecer um limite rígido para todas as componentes.

## 5. Treine PPO e compare fora do treino

Comece com **InvertedPendulum-v5**, em que é fácil entender se o agente fica em pé. Depois mude para Hopper; subir o retorno por pouco tempo não prova marcha estável. O script usa a implementação [PPO do Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html), com PyTorch em CPU.

```bash
python -m pip install -r requirements-ppo.txt
python treino_ppo.py --env InvertedPendulum-v5 --steps 30000 --seed 42 --out runs/pendulo-42
python treino_ppo.py --env Hopper-v5 --steps 1024 --seed 42 --out runs/hopper-smoke
```

O segundo comando só verifica o caminho coleta → treino → checkpoint → avaliação. Não prometa um Hopper resolvido em 1.024 passos. O treino padrão usa quatro ambientes em lote num único processo; isso não significa quatro processos paralelos. PPO coleta em blocos de 256 passos por ambiente, podendo ultrapassar a meta pedida até completar o bloco. O JSON registra o total real, média e dispersão do retorno, duração e os dois sinais finais. O checkpoint local é recarregado e comparado a ações aleatórias nas mesmas sementes de avaliação. Não carregue arquivos de modelo desconhecidos.

Para comparar algoritmos, repita com sementes de **treino** diferentes, mantenha separados ajuste e teste final e reporte retorno, variabilidade e taxa de sucesso ou falha. O script usa `--eval-seed 100042` e 10 episódios por padrão. Ao comparar várias execuções, mantenha esse conjunto comum congelado e use outras sementes para ajuste. Não escolha hiperparâmetros olhando esse teste final.

### O que saiu na execução local

Mac Apple Silicon, CPU, Python 3.13, semente de treino 42 e 10 episódios de avaliação por política. As colunas terminal/limite contam sinais separadamente.

| Ambiente | Passos de treino | Retorno aleatório → PPO | Duração média aleatória → PPO | Terminal/limite (PPO) |
| :-- | --: | --: | --: | --: |
| InvertedPendulum-v5 | 30.720 | 4,70 → 500,00 | 5,7 → 500 | 0/10 · 10/10 |
| Hopper-v5, teste curto | 1.024 | 11,12 → 99,84 | 19,0 → 61,1 | 10/10 · 0/10 |

No pêndulo, PPO chegou ao limite de 500 passos nas 10 avaliações. No Hopper, todos os episódios ainda terminaram pelo ambiente antes do limite. São observações de uma semente de treino, não um benchmark nem uma garantia de repetir os resultados.

## 6. Grave um episódio sem atrapalhar o treino

A renderização é opcional; deixe desligada no treino. Em uma sessão que tenha suporte gráfico compatível:

```bash
python -m pip install moviepy==2.2.1
python demo.py --env Hopper-v5 --horizon 60 --video runs/videos
```

`RecordVideo` precisa de `render_mode="rgb_array"` desde a criação do ambiente. Os frames são observações para humanos, não entram no treinamento deste exemplo. Em Linux sem display, um backend EGL ou OSMesa pode ser necessário, dependendo dos drivers; não copie essa configuração para macOS. Se aparecer erro OpenGL/GLFW, primeiro confirme que o demo sem vídeo funciona, depois configure o renderizador. Veja [gravação no Gymnasium](https://gymnasium.farama.org/introduction/record_agent/).

## 7. O que estudar depois?

1. **Controle contínuo:** compare PPO, SAC e TD3 no mesmo ambiente e no mesmo orçamento. Meça passos de interação, não só tempo de relógio.
2. **Avaliação do agente:** compare políticas, sementes e perturbações; não esconda falhas em uma média de recompensa.
3. **Observabilidade parcial e segurança:** tire parte do estado, compare histórico ou política recorrente e teste limites fora do treino. Depois volte a [Sim2Real](../12-sim2real/) para planejar a passagem da simulação à bancada.
4. **Se dados reais forem caros:** avance para RL offline e aprendizado por imitação. Compare com uma referência simples antes de coletar mais.

**Exercício:** duplique os subpassos do carrinho, ajuste o limite em decisões para preservar a duração física e compare com o mesmo PD. Depois mude a massa no XML. Se a política perder precisão, a simulação já mostrou uma mudança de distribuição controlada.
