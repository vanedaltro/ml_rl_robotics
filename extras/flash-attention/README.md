# FlashAttention na prática

Usamos o mesmo `TinyCausalLM("mha")` do [laboratório de KV cache](../kv-cache).
Em cada comparação preservamos pesos, sequência, posição, Q/K/V, escala e máscara causal.
Medimos o **prefill** de uma sequência inteira, não decodificação com KV cache, treino ou qualidade de geração.

## Rodar

Da raiz do repositório, com Python e PyTorch 2.15 (versão usada no laboratório):

```bash
cd extras/flash-attention
python -m unittest -v
python flash_lab.py --device cpu --output resultados_cpu_local.json
python flash_lab.py --device cuda --lengths 256 1024 2048 --repeats 50 --output resultados_cuda.json
```

O último comando requer GPU NVIDIA e PyTorch com CUDA e suporte a SDPA Flash para a combinação de hardware e formato. A referência usa `SDPBackend.MATH`; o kernel usa exclusivamente `SDPBackend.FLASH_ATTENTION`. Um kernel indisponível encerra o teste, sem fallback. Escolha comprimentos menores se MATH exceder a VRAM. Não confunda ausência de CUDA num Mac com ausência de GPU: este teste é para o backend CUDA.

Em CUDA, são comparados MATH e Flash em FP16 com os mesmos pesos, entradas e máscara. Os testes verificam saída da atenção e logits com `torch.testing.assert_close` (atol=0.003, rtol=0.01); CUDA events medem p50/p95. O pico de bytes ativos adicionais do alocador PyTorch é `max_memory_allocated - memory_allocated` após aquecimento. Inclui saída e temporários, não equivale à VRAM total do processo nem mede tráfego HBM. Há medições separadas para atenção com Q/K/V já projetados e prefill completo. Os números em CPU são tempo de relógio, não CUDA events.

## Resultado medido em CPU

PyTorch 2.15.0+cpu, FP32, batch 1, 4 cabeças de dimensão 8, uma thread, semente 42, 5 aquecimentos e 25 repetições por modo. [Dados brutos resumidos](resultados_cpu.json).

| Tokens | Prefill MATH p50 (ms) | Prefill por blocos p50 (ms) |
| ---: | ---: | ---: |
| 64 | 0,319 | 0,315 |
| 256 | 2,281 | 1,491 |
| 1024 | 29,969 | 14,463 |

Erro máximo nos logits entre o softmax por blocos e MATH: **5,96 × 10⁻⁷**. As variantes em CPU também foram verificadas contra o mini Transformer original. A variante em blocos é uma referência Python/PyTorch, **não** FlashAttention. Estes tempos ilustram apenas esta execução CPU; não são referência de GPU. **CUDA e pico de VRAM não foram medidos** no ambiente disponível.

Com 1024 tokens, uma matriz FP32 de scores [1,4,1024,1024] corresponde a 16 MiB; um bloco [1,4,64,64] corresponde a 64 KiB. São tamanhos teóricos de tensores específicos, não o pico total medido.

Fontes: [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691), [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
