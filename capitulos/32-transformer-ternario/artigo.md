# Capítulo 32 · Um Transformer consegue aprender só com −1, 0 e +1?

Se eu obrigar os pesos das camadas lineares a escolher entre três valores, preciso jogar fora a arquitetura do Transformer? **Não.** A atenção causal, a informação de posição e o objetivo de prever o próximo token continuam. O que muda é como algumas projeções guardam e usam seus pesos. E há duas maneiras bem diferentes de treinar com essa restrição.

Este laboratório continua os capítulos [sobre pesos ternários](https://github.com/vanedaltro/ml_rl_robotics/tree/main/capitulos/17-pesos-ternarios) e [sobre o mini Transformer causal](https://github.com/vanedaltro/ml_rl_robotics/tree/main/capitulos/20-transformer-treino). Treinamos três versões da mesma topologia em PyTorch: float, ternário com STE e ternário direto.

![Mapa do Transformer: operações em float e projeções ternarizáveis](figuras/01-arquitetura.png)

## A posição não vira ternária

A atenção não recebe, por si só, um vetor explícito com a posição de cada token. A máscara causal diz quais posições podem ser vistas; ela não substitui a representação de posição. Se trocarmos a ordem de palavras ou precisarmos distinguir a palavra anterior de uma palavra muito distante, o modelo precisa de um sinal de posição.

**Neste laboratório.** Somamos à representação de cada caractere um vetor aprendido para seu índice absoluto. Tanto o embedding de token quanto a tabela de posição são FP32 nos três modelos. Com contexto de 64, cada janela começa no índice 0. O código faz `embedding(token) + posição(índice)` antes do primeiro bloco.

**E se o modelo usar RoPE?** A ideia é aplicar rotações em pares de componentes de Q e K em função da posição, depois das projeções e antes do produto QKᵀ. As matrizes que projetam Q e K podem ter pesos ternários; a rotação ainda opera sobre as ativações, com senos e cossenos. V e o softmax não viram ternários por causa do RoPE. A mesma separação vale para uma codificação senoidal somada aos embeddings: ela não precisa mudar só porque algumas camadas trocaram o formato dos pesos. Não testamos RoPE neste experimento. [Paper do RoPE](https://arxiv.org/abs/2104.09864)

## O que muda na atenção?

No bloco causal, produzimos consultas, chaves e valores: **Q = XWQᵀ, K = XWKᵀ, V = XWVᵀ**. Pense em Q como a pergunta que cada posição faz, K como os índices pelos quais outras posições são encontradas e V como o conteúdo que elas entregam.

1. **Projeções Q, K e V.** Se uma camada usa pesos ternários, sua matriz guarda códigos T ∈ {−1, 0, +1}, com uma escala separada para ajustar a magnitude. Isso não limita Q, K e V a três valores. Por exemplo, com entrada [0,4; 0,7; 0,9], códigos [1; −1; 0] e escala 0,2, uma saída vale 0,2 × (0,4 − 0,7) = −0,06.
2. **Pontuação e máscara causal.** QKᵀ / √dₖ mede afinidade entre consultas e chaves. A máscara impede que o token veja o futuro. A divisão por √dₖ controla a escala dos logits da atenção.
3. **Softmax e combinação.** Transformamos as pontuações permitidas em probabilidades e fazemos a média ponderada de V. As duas operações continuam em ponto flutuante no laboratório.
4. **Projeção O e MLP.** A saída das cabeças volta à largura do modelo e passa pelo bloco feed-forward. As camadas lineares são candidatas à ternarização. Ativação não linear, somas residuais e normalização continuam em float.

No nosso código, Q/K/V são uma única projeção cortada em três, com quatro cabeças de 12 dimensões. Usam o mesmo modo que a projeção O e as duas projeções do MLP. Cada matriz ternária tem uma escala escalar. As LayerNorms vêm antes da atenção e do MLP; a projeção final compartilha a tabela de embeddings e fica em FP32. O MLP usa GELU e as somas residuais também ficam em FP32.

Portanto, ainda é um **Transformer decoder-only**: os próximos tokens usam a mesma máscara, os mesmos blocos e a mesma entropia cruzada. A atenção de contexto completo continua quadrática em comprimento, e usar pesos ternários não reduz automaticamente o cache de K/V. Mudar a representação de W e mudar o algoritmo de atenção são decisões separadas.

## Três formas de atualizar o mesmo modelo

![Comparativo float, ternário com STE e ternário direto](figuras/02-tres-treinos.png)

**1. Float.** Salvamos as matrizes e as atualizamos com AdamW. O forward e o otimizador trabalham com pesos float.

**2. Ternário com cópia float (STE).** A cada forward os pesos efetivos são quantizados em três níveis e escalados. O arredondamento é descontínuo; o *straight-through estimator* deixa passar uma aproximação do gradiente para atualizar a cópia float. Isso é treinamento com quantização, não uma conversão feita só no final. A formulação se inspira no [BitNet b1.58](https://arxiv.org/abs/2402.17764); nosso laboratório mantém as ativações em FP32 para focar na representação de pesos, não reproduz o pré-treino nem o pipeline de inferência da Microsoft. A [implementação PyTorch de referência que consultamos](https://github.com/dcgrigsby/bitnet/blob/main/src/bitnet/linear.py) também simula quantização das ativações.

**3. Ternário direto, sem cópia float.** Guardamos os códigos discretos e acumulamos um sinal a partir do gradiente. Quando ele passa de um limiar, podemos atravessar para outro estado: por exemplo, +1 → 0 e depois 0 → −1. O estado auxiliar não é uma segunda cópia do peso: ele indica a direção em que a atualização vem insistindo. A implementação se inspira no [BitBop](https://github.com/ValerioDolci/bitbop), mas é um experimento à parte.

No nosso STE, uma expressão curta mostra a separação entre os dois caminhos:

```python
q, escala = absmean(peso.detach())          # q contém somente −1, 0, +1
peso_usado = (q * escala).detach() + (peso - peso.detach())
saida = F.linear(x, peso_usado)
```

O segundo termo vale zero no forward e tem derivada 1 em relação a `peso`. No direto, não há `peso` float persistente para essas projeções: desempacotamos os trits, o autograd fornece um gradiente temporário, e a atualização usa um momento BF16 com limiares baseados no RMS do momento de cada linha: 2× para ir a zero e 2,75× para sair de zero. Depois, guardamos o novo estado em dois bits e zeramos o momento dos pesos que mudaram.

**Por que “1,58 bit”?** Três estados têm capacidade de log₂(3) ≈ 1,585 bits por código equiprovável. Isso não diz quantos bytes um tensor realmente ocupa. É possível empacotar quatro códigos em um byte com dois bits por peso; ainda há escalas, pesos mantidos em float, gradientes temporários, ativações e estado do otimizador. E, se para chamar a multiplicação de matrizes você expande tudo para float, não ganha automaticamente velocidade ou memória de pico. **Tamanho do peso salvo, memória de treino e latência são medidas diferentes.**

## O que o treinamento mostrou

Usamos Tiny Shakespeare, com tokenização por caractere. O vocabulário é ajustado só no treino e o texto é separado em trechos contíguos de treino, validação e teste (80/10/10). O modelo tem dois blocos, largura 48, quatro cabeças, contexto de 64 caracteres e **43.584 pesos equivalentes** sem contar as oito escalas da variante direta. Cada uma das três sementes (11, 23, 37) recebeu os mesmos lotes por variante e **409.600 alvos de treino**, em 400 passos. A avaliação usa 6.144 alvos por split, os mesmos para todas as variantes. Ativações em FP32 em todas elas. [Origem do corpus](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

| Variante | Perplexidade no teste (média ± desvio amostral) | Tempo médio da execução |
| --- | ---: | ---: |
| Float | 15,41 ± 0,29 | 3,64 s |
| STE | 18,16 ± 0,78 | 3,48 s |
| Direto | 36,29 ± 0,77 | 4,65 s |

A menor perplexidade foi a do **float nas três sementes**, depois STE, depois o direto. Isso não quer dizer que o direto não aprendeu: a curva de validação cai, mas ele ainda ficou atrás com estes limiares e esse orçamento. Ao final, **4,2%** dos trits diretos diferiam da inicialização, em média, e nenhum mudou nos últimos dez passos. Isso sugere investigar os limiares e a duração do treino, não concluir que o método chegou ao seu limite. Não fizemos busca de hiperparâmetros para cada método. O tempo em CPU inclui avaliações e varia com a máquina; números tão curtos não sustentam uma diferença de velocidade entre float e STE.

No modo direto, as **36.864 entradas das projeções** ficam em **9 KiB** empacotados, antes das escalas e dos demais parâmetros. A mesma quantidade de pesos em FP32 ocupa **144 KiB**. O momento BF16 acrescenta **72 KiB** para essas projeções no treinamento. A média de zeros no corpo ao final foi **27,8%**. Isso é contabilidade de tensores específicos, não medição de pico de RAM. O código desempacota para multiplicar em FP32 e não mede velocidade de inferência.

![Curvas de perda e perplexidade registradas pelo treinamento](figuras/03-resultados.png)

O objetivo é prever o próximo token. Perplexidade é exp(perda média por token); menor é melhor nesse mesmo conjunto e tokenizador. Uma diferença local não prova que o ternário machuca mais ou menos Transformers em geral. Também não extrapolamos os tempos de CPU para kernels INT2, GPU, um modelo de bilhões de parâmetros ou robôs em campo.

## Por que isso entra na nossa série de ML e RL?

Aqui a tarefa é **modelagem de linguagem**, sem recompensa ou interação com ambiente. A ligação com robótica vem no próximo passo: se um Transformer temporal for parte de uma política que observa um histórico de sensores, podemos aplicar a mesma restrição às projeções e comparar **taxa de sucesso, comportamento fora do nominal e latência no equipamento**. Perplexidade não responde se uma política recupera o equilíbrio. É preciso medir a decisão e o prazo no ambiente.

[Código e instruções para reproduzir no GitHub](https://github.com/vanedaltro/ml_rl_robotics/tree/main/capitulos/32-transformer-ternario)
