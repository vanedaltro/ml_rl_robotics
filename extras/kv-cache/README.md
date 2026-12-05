# KV cache no mini Transformer causal

Este extra adapta o **esqueleto didático** do [mini Transformer do capítulo 18](https://github.com/vanedaltro/ml_rl_robotics/blob/main/capitulos/18-mixture-of-experts/lab_moe.py#L63): 32 canais, quatro cabeças Q de oito canais, um bloco causal pré-normalizado e residual. O MLP aqui é denso, o vocabulário tem 32 IDs, e a tabela posicional aprendida é maior (1.024 posições por padrão). Não carrega os pesos daquele capítulo. Os modelos têm pesos aleatórios reproduzíveis: o objetivo é medir armazenamento e verificar a implementação, não avaliar qualidade de geração.

## Rodar

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python kv_cache.py --out resultados.json
```

O laboratório roda em CPU, sem datasets, GPUs ou download de modelos. Para uma execução curta: `python kv_cache.py --prompt 16 --new-tokens 4 --repeats 3 --out smoke.json`.

## O que entra no cache

**Prefill:** processe o prompt todo com uma máscara triangular e salve K e V para cada posição (ou o par latente + chave rotativa, no MLA). **Decode:** processe apenas o novo token, acrescente suas entradas e consulte o histórico válido. Se o prompt tem \(P\) tokens e a consulta é um bloco de \(C\) tokens, a consulta de índice local \(i\) pode atender a chaves de índice \(j \le P+i\). Isso impede também que um token leia o futuro dentro do bloco recém-acrescentado. Use a mesma posição absoluta para embeddings e RoPE. O cache é pré-alocado e só a fatia válida é usada.

A máscara padrão `is_causal=True` do PyTorch alinha a causalidade no canto superior esquerdo em chamadas não quadradas. Em decode com Q de comprimento 1 e K de comprimento 3, isso pode mostrar apenas K da posição 0. A máscara explícita usa o deslocamento do prefixo; em decode de um token sem padding e sem posições futuras na fatia, a máscara pode ser omitida. O teste negativo usa valores 1, 3, 8: o caminho incorreto devolve 1; o correto, 4.

| Variante | O que guarda por token em uma camada | Bytes medidos em FP32 |
|---|---|---:|
| MHA | K e V para cada uma de 4 cabeças | 256 |
| GQA | K e V para cada um de 2 grupos; quatro cabeças Q continuam | 128 |
| MQA | Um K e um V compartilhados pelas quatro cabeças Q | 64 |
| MLA didático | Latente de 8 canais e uma chave RoPE compartilhada de 4 canais | 48 |

Para MHA, GQA ou MQA, com as mesmas dimensões de K/V, conte **2 × camadas × cabeças KV × canais por cabeça × bytes por elemento** por token e por sequência. Multiplique por tokens armazenados e pelo batch para obter os bytes brutos. Exemplo teórico: 32 → 8 cabeças KV representa 75% menos bytes ao manter os demais fatores iguais. No MLA deste laboratório, usamos (8 + 4) × 4 = 48 bytes; essa proporção é específica às dimensões escolhidas. Os valores vêm dos tensores alocados, sem overhead do alocador, memória temporária, pesos do modelo, buffers de atenção ou arquivo serializado. A memória reservada usa a capacidade; os bytes usados contam só posições válidas.

**MLA:** a referência sem cache expande K/V de conteúdo por cabeça a partir do latente `c`. O caminho com cache calcula o produto escalar com `q W_k^T` e `c`, agrega `∑ p c` e só então aplica `W_v`. Uma chave rotativa compartilhada é armazenada separadamente e entra no mesmo escore. Isso reproduz a ideia algébrica, **não** a arquitetura completa, os pesos ou os kernels do DeepSeek. A tabela de posições aprendida é comum a todas as variantes do mini modelo; no MLA acrescentamos o ramo RoPE desacoplado.

## O que medimos

PyTorch 2.15.0+cpu, Linux x86-64, FP32, uma thread. Semente dos pesos 42; exemplos sintéticos com semente 2026. Comparamos os logits da sequência inteira (lote 2, comprimento 19) contra o fluxo com cache token a token e em blocos [5, 2, 7, 5]. A maior diferença absoluta entre variantes foi **5,96 × 10⁻⁷** no fluxo token a token e **3,58 × 10⁻⁷** em blocos. Isso é paridade com tolerância numérica **dentro** de cada arquitetura, não igualdade entre MHA/GQA/MQA/MLA. Todas também produziram os mesmos 16 IDs greedy entre seus caminhos com e sem cache.

Latência em **milissegundos por uma execução inteira**, lote 1, prompt de 128 + 16 novos tokens, 3 aquecimentos por caminho, 21 repetições em ordem alternada. O tempo inclui prefill, alocação do cache e argmax. Não é um ranking de arquiteturas: cada implementação e o ambiente influem. Os cálculos são densos, não são kernels de produção; cache evita recalcular as representações antigas, mas a consulta densa ainda cresce conforme o passado visível.

| Variante | p50 / p95 sem cache (ms) | p50 / p95 com cache (ms) |
|---|---:|---:|
| MHA | 8,899 / 11,289 | 3,431 / 5,763 |
| GQA | 9,651 / 10,597 | 3,606 / 4,289 |
| MQA | 9,091 / 13,930 | 3,382 / 4,412 |
| MLA | 12,484 / 21,892 | 5,884 / 6,540 |

Referências: [GQA](https://arxiv.org/abs/2305.13245), [DeepSeek-V2, seções 2.1.2–2.1.4](https://arxiv.org/html/2405.04434v5#S2.SS1), [RoFormer](https://arxiv.org/abs/2104.09864), [documentação de SDPA no PyTorch](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html).
