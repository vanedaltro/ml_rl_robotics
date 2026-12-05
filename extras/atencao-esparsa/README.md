# Atenção esparsa no mini Transformer

Mesmo [mini Transformer de RoPE e YaRN](../rope-yarn), com atenção completa, janela local e seleção top-k. O programa importa o módulo vizinho `extras/rope-yarn/rope_yarn.py`. Rode a partir de um clone do repositório ou mantenha os dois diretórios lado a lado.

```bash
cd extras/atencao-esparsa
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m unittest -v
python sparse_attention.py --steps 800 --index-steps 220 --n 256 --k 16
```

## O que é comparado

- **Qualidade**: treina o bloco causal do capítulo anterior com atenção completa e RoPE puro em até 32 tokens, congela os pesos e treina só o índice de quatro canais por 220 passos. Alvo do índice: média das distribuições densas por cabeça, ajustada por KL. Não recebe a posição correta como rótulo, nem o valor de saída. Três sementes (7, 13, 23). Na avaliação, todos os métodos usam a mesma configuração YaRN ×4. Em cada célula, 256 prompts são reaproveitados pelas três sementes, totalizando 768 avaliações, não 768 prompts distintos.
- **Estratégias**: completa; últimas 16 posições, incluindo a consulta; top-16 via índice compartilhado e `gather`; e o mesmo top-16 com uma máscara aplicada **depois** dos scores densos. Apenas a última consulta é avaliada. Esta extração é equivalente ao mini Transformer completo de um bloco, mas não é uma estratégia de prefill para um Transformer multicamada.
- **Cobertura**: verifica se a posição-alvo entrou na seleção, separadamente de acertar o valor. Adivinhar também dá acertos ocasionais. Comparamos a janela e top-k com o mesmo orçamento, não latência de kernels de produção.
- **Tempo**: CPU x86-64, uma thread, PyTorch 2.15.0+cpu, FP32, lote 1, uma consulta, quatro cabeças de oito canais. Q/K/V e Q/K do índice são pré-projetados; inclui seleção e gather nos caminhos totais, não inclui modelo inteiro, projeções, atualização do cache ou prefill. Cada medição é uma média de 30 chamadas; p50 e p95 de 91 medições. p50 das partes medidos separadamente não devem ser somados.
- **Não implementa** MLA, compressão na sequência, regras de reuso entre camadas, indexação hierárquica ou kernels do DeepSeek. O cache principal inteiro permanece na memória neste laboratório. As projeções do índice são aprendidas, mas a busca varre todos os candidatos válidos.

## O que saiu

Em 128 tokens, alvo a distância 120: completa **749/768 (97,53%)**, janela **99/768 (12,89%)**, top-16 **748/768 (97,40%)**. O índice encontrou a posição-alvo em **758/768 (98,70%)**, e a janela em **0/768**. Máscara e gather produziram os mesmos acertos e diferiram no máximo em **5,13 × 10⁻⁶** na saída da atenção.

| Posições | Densa | Só seletor | Top-k + máscara | Top-k + gather |
|---:|---:|---:|---:|---:|
| 128 | 12,11 µs | 5,65 µs | 31,44 µs | 27,14 µs |
| 1.024 | 35,60 µs | 11,42 µs | 61,37 µs | 34,15 µs |
| 4.096 | 108,78 µs | 31,33 µs | 180,57 µs | 53,98 µs |
| 16.384 | 459,88 µs | 93,95 µs | 697,55 µs | 124,77 µs |

O crossover é deste benchmark, não um limite universal. Os menores tensores da atenção principal não eliminam varredura, seleção ou memória do cache. Dados completos: `resultados.json`.

Fontes primárias: [DeepSeek-V3.2 §2.1](https://arxiv.org/html/2512.02556) · [DeepSeek-V4 §2.3](https://arxiv.org/html/2606.19348) · [DeepSeek-V4.1-Flash: model card e relatório](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).
