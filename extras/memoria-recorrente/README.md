# Atenção híbrida e memória recorrente

Quatro blocos causais, o mesmo problema de recuperação de fatos e três misturadores:
MHA em todas as camadas, regra delta com portas em todas as camadas e um híbrido
com três camadas delta e uma de atenção completa. O híbrido é didático, inspirado
no pré-treino inicial do Qwen3.8-Flash-Next; **não implementa QSA**.

## Reproduzir em CPU

Clone o repositório inteiro. O script importa literalmente as peças e o gerador
de dados do capítulo irmão `extras/rope-yarn`.

```bash
cd extras/memoria-recorrente
python -m pip install -r requirements.txt
python -m unittest -v
python memoria_recorrente.py --steps 600 --n 256 --batch-size 48 --seeds 7 13 23
```

Use `--steps 5 --n 16 --seeds 7 --out fumaça.json` para checar o fluxo rapidamente.
Não compare a acurácia desse teste rápido com a execução completa.

| Arquivo | Função |
|---|---|
| `memoria_recorrente.py` | `delta_step`, três arquiteturas, treino e avaliação |
| `test_memoria_recorrente.py` | Aritmética da memória, causalidade, gradientes, bytes e paridade por blocos |
| `resultados.json` | Acertos, NLL, bytes, parâmetros e erro de paridade por semente |

## Controle experimental

- 600 atualizações, lote 48, até 32 tokens, três sementes para cada arquitetura.
- As três arquiteturas veem os mesmos lotes por semente. Os 256 exemplos de cada
  célula de teste são os mesmos para todas as arquiteturas e sementes. São 768
  avaliações agregadas por célula, não 768 entradas independentes.
- Distância fixa de 8 com sufixos idênticos; distância T−4 para estresse; comprimento
  128 e distância 96 para variar 2, 8 e 24 chaves distratoras.
- O teste de diversidade também altera quantas vezes cada chave é repetida; não
  mede semelhança entre vetores. O teste aritmético usa chaves unitárias e verifica
  interferência em uma escrita controlada.
- A recursão percorre tokens, não profundidade. Usamos YaRN ×8 somente nas camadas
  de atenção durante avaliação, sem retreino. As camadas delta processam na ordem.
- Em FP32, lote 1, cada matriz de estado delta ocupa 1.024 B por camada, enquanto o
  K/V MHA ocupa 256 B por token por camada. A 128 tokens: 128/4/35 KiB
  para MHA/delta/híbrido. Não é RAM total; pesos, ativações e alocações ficam fora.
- Sem latência medida. O laço sequencial em Python não representa um kernel de
  produção. O cache didático usa concatenação, evitando prometer custo de runtime
  que dependeria de alocação, projeções e kernels.

## Experimentos para estender

1. Reescreva a mesma chave com valor diferente e confira a última escrita.
2. Fixe 128 tokens e distância 96; compare uma nova distribuição de repetição
   mantendo o mesmo número de chaves distintas.
3. Substitua MHA pelo seletor didático do capítulo de atenção esparsa; contabilize
   separadamente o histórico retido e o custo de seleção. Isso ainda não é QSA.

Referências: [Gated Delta Networks](https://arxiv.org/abs/2412.06464),
[relatório Qwen](https://arxiv.org/abs/2608.30320),
[ficha Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).

## Medição de referência

CPU x86-64, PyTorch 2.15.0+cpu, FP32, uma thread por execução. Dez testes
passaram; maior diferença de logits na paridade por blocos: 1,86e-5.

| Cenário | MHA | Delta | Híbrido |
|---|---:|---:|---:|
| 32 tokens, distância 8 | 99,09% | 72,01% | 100,00% |
| 256 tokens, distância 8 | 93,10% | 50,39% | 98,96% |
| 256 tokens, distância 252 | 92,06% | 14,06% | 98,70% |
| 128 tokens, distância 96, 2 distratores distintos | 99,48% | 43,75% | 99,87% |
| 128 tokens, distância 96, 24 distratores distintos | 99,61% | 21,35% | 100,00% |

O híbrido manteve margens melhores neste treino; nada aqui é um benchmark do
Qwen ou um teste de recuperação em textos reais.
