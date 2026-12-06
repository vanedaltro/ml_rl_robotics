# Quantização do KV cache no mini Transformer

Laboratório da série de ML/RL. Reutiliza `TinyCausalLM("mha")` de [KV cache](../kv-cache), com K/V guardados em FP32, 8, 4 ou 2 bits. Pesos e operações da atenção não são quantizados. A implementação didática inspira-se no [KIVI](https://arxiv.org/abs/2402.02750), mas descompacta o contexto para atenção em FP32 e não mede pico de memória.

![Eixos de agrupamento de K e V](figuras/01-eixos.svg)

## Como rodar

A partir da raiz do repositório, com Python 3.10+:

```bash
cd extras/kv-quantizacao
python -m pip install -r requirements.txt
python -m unittest -v
python quant_lab.py --steps 600 --samples 384 --seeds 41 42 43 --out resultados-local.json
```

Para um smoke test que não produz números comparáveis:

```bash
python quant_lab.py --steps 12 --samples 16 --seeds 41 --out smoke.json
```

`python render_figuras.py` recria os SVGs a partir de `resultados.json`, sem dependências adicionais.

## O que medir

- **Escolha correta do valor:** uma chave relevante aparece uma vez no prefixo. O último token pergunta por ela. Cada semente avalia 384 exemplos por combinação de comprimento (32, 64, 128) e distância (4, metade, comprimento − 4). As quatro precisões recebem as mesmas entradas em cada semente.
- **Consistência:** aguardamos paridade dos logits de FP32 com e sem cache, não exigimos que os logits quantizados sejam idênticos. Contamos decisões alteradas, acertos perdidos e recuperados.
- **Memória:** tamanho dos tensores persistentes do cache, não pico de RAM. Guardamos o mínimo e o passo em FP32 por grupo; a cauda tem de 8 a 15 tokens FP32. A tabela é para um contexto de 128 tokens, uma sequência, uma camada e quatro cabeças K/V de dimensão oito.
- **Tempo:** CPU com um thread; prefill do prefixo e consulta final, incluindo alocação, quantização e desquantização. Lote um, 20 medições após quatro aquecimentos por precisão, em ordem alternada, por semente. Não representa velocidade de geração contínua nem de um kernel em GPU.

| Cache | Bytes persistentes | Bytes/token | Economia vs FP32 |
|:--|--:|--:|--:|
| FP32 | 32.768 | 256 | 0% |
| 8 bits | 17.408 | 136 | 46,88% |
| 4 bits | 13.568 | 106 | 58,59% |
| 2 bits | 11.648 | 91 | 64,45% |

![Composição do armazenamento](figuras/02-bytes.svg)

## Resultados e limites

Em Linux x86-64, PyTorch 2.15.0+cpu, todas as precisões acertaram **1.152/1.152** consultas a 124 tokens de distância em sequências de 128 tokens, e **10.368/10.368** nas nove combinações de comprimento e distância. Nenhum argmax mudou. O maior desvio de logit observado em 2 bits foi de 3,0593. A mediana dos p50 por semente em CPU foi **0,77 ms em FP32 e 3,06 ms em 2 bits**, cerca de quatro vezes mais lento neste código. Os nove testes passaram.

![Acertos por distância](figuras/03-acertos.svg)

Dados completos e ambiente em [resultados.json](resultados.json). Teste sintético com inicialização que separa as identidades de chave e valor nos embeddings; não extrapole para conversas, respostas longas, outros modelos ou GPU. Não houve quantização de pesos nem troca de arquitetura. Reduzir bits do payload não equivale a reduzir na mesma proporção a memória total do processo.
