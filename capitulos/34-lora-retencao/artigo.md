# LoRA na prática: como ensinar uma tarefa nova sem reescrever o modelo?

Um modelo aprendeu a executar um comando. Depois eu o treino só em um segundo comando. Quando volto ao primeiro, ele ainda funciona? Esse é o teste que interessa, porque a perda da tarefa nova pode cair mesmo enquanto a habilidade antiga se deteriora.

O [capítulo 24](https://github.com/vanedaltro/ml_rl_robotics/tree/main/capitulos/24-fine-tuning) apresentou o problema do esquecimento. Aqui, construímos um **mini modelo de linguagem causal em PyTorch** e adaptamos o mesmo checkpoint de duas formas: ajustando todos os pesos e usando **LoRA**. É um Transformer de laboratório, com dados sintéticos e vocabulário pequeno. A ideia é isolar a adaptação, não simular um assistente de uso geral.

![Capa: LoRA, capacidade nova e base intacta](figuras/00-capa.png)

## O que exatamente a LoRA congela?

Imagine uma camada linear com pesos W₀. No ajuste completo, o otimizador pode modificar a própria matriz. Na LoRA, mantemos W₀ congelada e treinamos uma correção de posto baixo: **ΔW = (α/r) BA**.

- A mapeia a entrada de dimensão dᵢ para r componentes.
- B mapeia esses r componentes para a saída de dimensão dₒ.
- O posto máximo da correção é r. A matriz W₀ continua do mesmo tamanho e pode ter posto maior.
- Uma camada dᵢ → dₒ ganharia **r(dᵢ + dₒ)** parâmetros treináveis em vez de atualizar **dᵢdₒ** pesos densos. Para 512 → 512 e r = 4, são 4.096 números no adaptador, contra 262.144 na matriz original.

![Diagrama: caminho base e caminho LoRA se somam](figuras/01-dois-caminhos.png)

No código a ideia fica assim, com a base congelada e B inicializada com zeros:

```python
y_base = linear_base(x)
if not adaptador_ativo:
    return y_base
return y_base + (alpha / r) * F.linear(F.linear(x, A), B)
```

Como B começa em zero, a correção inicial é zero. O backpropagation ainda atravessa o modelo para calcular os gradientes de A e B. Congelar W₀ evita atualizá-la; não elimina o custo das ativações nem torna o modelo inteiro menor em memória. [Paper original de LoRA, Hu et al.](https://arxiv.org/abs/2106.09685) · [Implementação de referência](https://github.com/microsoft/LoRA)

## Adicionar uma habilidade não é o mesmo que preservá-la no modo ativo

Há duas perguntas que precisam de dois testes diferentes:

1. **O checkpoint original continua íntegro?** Se mantivermos os pesos e buffers da base intactos e o adaptador separado, desligá-lo deve recuperar a base. No laboratório, verificamos os tensores e comparamos os logits no modo de avaliação.
2. **O modelo adaptado ainda executa as duas tarefas?** Quando a LoRA está ligada, a correção pode afetar entradas antigas. Mesmo sem mudar W₀, o comportamento mudou. É aqui que medimos interferência.

Um adaptador especializado pode ser acionado apenas para a tarefa nova. Para um único modelo atender as duas tarefas com a LoRA sempre ligada, outra opção é **replay**: misturar exemplos autorizados da tarefa anterior ao ajuste. [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) observou melhor retenção que o ajuste completo nas condições estudadas, mas também desvantagem na adaptação ao novo domínio. Não é uma garantia de resultado.

## O laboratório

O modelo lê seis tokens: `[comando, a, b, c, d, SEP]` e prevê o token da resposta de forma causal.

- **Tarefa antiga:** copiar o primeiro dígito. Para `[PRIMEIRO, 2, 7, 5, 9, SEP]`, a resposta é `2`.
- **Tarefa nova:** copiar o último dígito. Na mesma entrada, trocando apenas o comando para `ÚLTIMO`, a resposta é `9`.

O Transformer usa dois blocos, largura 32 e quatro cabeças. Adaptamos **Q e V** nos dois blocos, com r = 4 e α = 8. Embeddings, K, projeção de saída da atenção, MLP, normalizações e cabeça de saída ficam congelados na LoRA. A perda é entropia cruzada apenas no token de resposta. O acerto exato é acertar esse único token por argmax, não uma geração longa.

Das 10.000 tuplas possíveis, 8.000 foram separadas para treino, 1.000 para validação e 1.000 para teste. As tarefas usam o mesmo conjunto de teste, sem repetir tuplas do treino. Para cada uma das três sementes, treinamos a base na tarefa antiga por 250 passos. Depois, cada ajuste começa com a mesma base e recebe as mesmas **11.520 apresentações de exemplos da tarefa nova em 180 passos**. O braço de replay acrescenta **2.880 apresentações antigas** (16 por passo, ao lado de 64 novas), portanto usa mais dados no total. São apresentações com reposição, não exemplos únicos.

## O resultado

A tabela mostra a média de acerto exato nas três sementes. Cada avaliação usa 1.000 entradas inéditas por tarefa:

| Configuração | Tarefa antiga | Tarefa nova |
| --- | ---: | ---: |
| Base antes da adaptação | 100,0% | 9,5% |
| Ajuste completo, só tarefa nova | 9,5% | 100,0% |
| LoRA ligada, só tarefa nova | 13,3% | 100,0% |
| A mesma LoRA desligada | 100,0% | 9,5% |
| LoRA ligada com replay | 93,0% | 98,3% |

- **LoRA não impediu o esquecimento com o adaptador ligado.** Ajustar só na tarefa nova derrubou a antiga de 100,0% para 13,3% com LoRA e para 9,5% com ajuste completo. Os 9,5% da base na tarefa nova não indicam domínio dela: em parte das tuplas, primeiro e último dígitos coincidem; acertar por coincidência é compatível com essa marca.
- **Desligar recuperou a base.** Os pesos congelados ficaram iguais e os logits bateram **bit a bit** na auditoria com todos os exemplos de teste das duas tarefas. A recuperação também devolveu a tarefa nova ao nível da base: o adaptador é que oferecia a nova habilidade.
- **Replay foi a variante que conciliou as duas tarefas neste teste:** 93,0% na antiga e 98,3% na nova. É uma troca: preservou muito mais da tarefa antiga, mas a média na nova não chegou aos 100,0% obtidos sem replay. Não testamos ajuste completo com replay. Não dá para atribuir esse ganho à LoRA isoladamente.
- **Quantos parâmetros treinamos?** 1.024 no adaptador, contra 17.792 no ajuste total. Isso é cerca de 5,8% da contagem atualizada no ajuste completo. Não é uma medida de RAM ou latência.

![Comparação de acerto na habilidade antiga e na nova](figuras/02-resultados.png)

**Cuidado com a interpretação:** os testes avaliam combinações de tokens não usadas no treinamento sob as mesmas regras sintéticas. Eles não medem conhecimento de mundo, generalização para instruções abertas ou qualidade em produção. Também não atribuímos uma queda do modelo adaptado ao mesmo mecanismo em todos os Transformers.

## O que eu faria em um projeto real

- **Se as rotas forem separáveis**, mantenha a base versionada e os adaptadores separados. Ative o adaptador só na tarefa que precisa dele. Teste entradas ambíguas para verificar o roteamento.
- **Se a LoRA ficar sempre ligada**, acompanhe a tarefa nova e um conjunto de regressão das antigas. Use replay ou regularização se a retenção cair e compare sob o mesmo orçamento de exemplos. Escolha o checkpoint na validação, não no teste final.
- **Se for fundir os pesos para deploy**, preserve o modelo-base original. O modelo exportado por `merge_and_unload()` deixa de ter o mesmo botão para desligar o adaptador. Meça a equivalência numérica e a latência no hardware alvo. [Guia de LoRA no PEFT](https://huggingface.co/docs/peft/en/conceptual_guides/lora)

Em um modelo do Hugging Face com um adaptador PEFT ainda separado, a ideia da auditoria fica assim. Use o mesmo lote, o mesmo checkpoint, a mesma precisão e o modo de avaliação nos dois caminhos:

```python
adaptado.eval()
with torch.inference_mode():
    logits_com_lora = adaptado(**lote).logits
    with adaptado.disable_adapter():
        logits_sem_lora = adaptado(**lote).logits
```

O teste de retenção continua sendo avaliar **as duas tarefas com a LoRA ligada**. O bloco acima serve para diagnosticar a diferença e confirmar o caminho de volta à base.

Isso prepara o próximo artigo sobre espaço dos pesos: aqui **o otimizador aprende A e B a partir de exemplos**. Em abordagens como Text-to-LoRA, uma rede já treinada **gera** A e B para uma tarefa. São etapas diferentes. [Text-to-LoRA](https://arxiv.org/abs/2506.06105)

[Código, testes e resultados do capítulo 34](https://github.com/vanedaltro/ml_rl_robotics/tree/main/capitulos/34-lora-retencao)
