# Lab 10 · JAX, equações diferenciais e controle

Continuação do [benchmark PPO × SAC × TD3](../09-ppo-sac-td3/). Aqui a planta é um carrinho-pêndulo ideal sem trilho ou atrito, expressa em JAX. Não é o mesmo ambiente MuJoCo.

![JAX: uma função, três transformações](figuras/01-transformacoes.png)

## Rode o laboratório

```bash
cd robotica-com-rodas/10-jax
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python laboratorio.py
python laboratorio.py --x64
python -m unittest -v
```

No Windows PowerShell, ative com ` .venv\Scripts\Activate.ps1 ` (sem os espaços externos). O caminho acima é para CPU. Para conferir a analogia com PyTorch, instale PyTorch para seu ambiente e execute `python comparacao_torch.py`. Sem Torch, o teste de paridade é pulado.

### Três experimentos

1. **Gradientes por exemplo:** `jit(vmap(grad(loss)))` e regressão de um peso. Com PyTorch, faça a mesma comparação usando `torch.func`. Tempo de um não é comparado ao do outro.
2. **EDO e problema inverso:** o RK4 integra uma mola ideal. A solução exata é `cos(ω·t)`. Para um alvo sintético sem ruído, o ajuste encontrou `ω ≈ 1,7 rad/s` partindo de `1,2`, com MSE final próximo de `3e-14` no próprio conjunto de ajuste. É um teste controlado, não validação com dados reais.
3. **Rollouts e gradiente:** `scan` no tempo, `vmap` nos mundos. São 64 trajetórias × 48 passos de 20 ms. A política tem quatro pesos e força limitada suavemente por `tanh`. Descida do gradiente do **modelo conhecido** reduziu o custo médio por passo de 0,02275 para 0,01253 no ajuste e de 0,02533 para 0,01447 em condições iniciais separadas. Não é PPO nem inferência embarcada.

O JSON gerado exibe tempos locais da primeira chamada e do lote aquecido com sincronização. São medidas educativas, não garantia de 10 ms para controle real. Não extrapole os resultados para contatos, outras dinâmicas, GPUs ou um robô físico. Versões detalhadas e uma captura de referência estão em `resultados-cpu.json` e neste README. Testado em Linux x86-64.

Para regenerar as três imagens (dependência opcional): `python -m pip install matplotlib`, depois `python gerar_figuras.py .`.

Fontes: [JAX](https://docs.jax.dev/en/latest/key-concepts.html), [torch.func](https://docs.pytorch.org/docs/stable/func.html), [Diffrax](https://docs.kidger.site/diffrax/), [solve_ivp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html), [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html).

Validação: Python 3.12.14, JAX 0.12.1 e PyTorch 2.15.0+cpu. Oito testes passaram, incluindo paridade de gradientes entre frameworks, solução analítica da EDO e checagem do gradiente do controle por diferenças finitas. O modo `--x64` também foi executado. Não houve teste com aceleradores.
