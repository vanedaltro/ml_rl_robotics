# Decodificação especulativa no mini Transformer

Parte 5 da série. Geração normal e especulativa com **o mesmo modelo causal e KV cache** do [capítulo de cache](../kv-cache/). O rascunhador é um índice simples de continuações do prompt; a decisão final é do alvo. Este não é um benchmark de MTP, DSpark ou DeepSeek.

## Executar

Clone o repositório inteiro: o laboratório importa o modelo de `../kv-cache/kv_cache.py`. O ambiente usado na medição foi Python 3.12, PyTorch 2.15.0+cpu, Linux x86-64 (Xeon 8573C), CPU com um thread de operação.

```bash
cd extras/decodificacao-especulativa
python -m pip install -r requirements.txt
python -m unittest -v
python especulativa.py --steps 320 --repeats 24 --new-tokens 48 \
  --output minha-medicao.json
```

O script treina o mini Transformer (14.624 parâmetros) numa tarefa de 32 símbolos com próximo token dado por `(token + 1) % 32`. Os prefixos de treino são aleatórios e o rótulo de cada posição vem da regra. Benchmarks usam quatro prompts por cenário, 48 tokens novos, larguras de 1, 2, 4 e 8, com três execuções de aquecimento por modo e 24 medições por configuração com ordem rotativa.

## O que conferir

1. **Alinhamento:** o primeiro palpite é comparado aos logits anteriores ao bloco; cada palpite posterior usa os logits da posição anterior no bloco.
2. **Rollback:** depois do primeiro erro, só o prefixo aceito fica visível. A correção sobrescreve a primeira posição rejeitada. No fim de um bloco totalmente aceito, o último logit permite emitir um bônus.
3. **Métrica:** aceitação = candidatos aceitos / propostos. Sem propostas, o valor é `null`. Os contadores somam os quatro prompts. Os temporizadores principais incluem as etapas na execução, mas não instrumentam cada trecho. O perfil de lookup, verificação e commit vem de repetições separadas; medianas de componentes não são aditivas.
4. **Amostragem:** o gerador é greedy. O exercício separado de três tokens calcula a distribuição produzida pela correção residual e pela correção ingênua, além de uma simulação de 100.000 sorteios.

| Cenário | Normal p50 decode | K=8 p50 decode | Chamadas do alvo (sem prefill) |
|---|---:|---:|---:|
| Ciclo repetido | 10,15 ms | 2,74 ms | 188 → 44 |
| Sem par anterior | 10,03 ms | 9,66 ms | 188 → 188 |
| Rascunho errado | 9,40 ms | 23,73 ms | 188 → 376 |

Referência: [resultados.json](resultados.json). **11 testes passaram**. Todas as 48 combinações de prompt e largura produziram os mesmos IDs greedy da referência. K=8 foi 3,70× mais rápido no caso repetido, mas levou 2,52× o tempo normal com rascunho errado. Sem propostas, a pequena diferença de p50 não sustenta ganho. O caso repetido processou 188 tokens de entrada no decode, iguais aos da referência, mas em menos chamadas. No cenário errado, o alvo processou 1.580 contra 188. Não extrapole estes resultados de CPU, lote 1 e dados sintéticos para um LLM de produção.

## Referências

- [Leviathan et al.: Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Hugging Face Transformers: Assisted Decoding](https://huggingface.co/docs/transformers/main/assisted_decoding)
- [DeepSeek-V3: MTP](https://arxiv.org/html/2412.19437#S2.SS2)
- [DeepSeek-V4.1-Flash: relatório oficial](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- [DSpark](https://arxiv.org/abs/2607.05147)
