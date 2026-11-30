# Mini Transformer ternário: float, STE e trits treinados diretamente

Três decoders de caracteres treinados do zero em PyTorch/CPU. Eles compartilham
a arquitetura, as sementes, as janelas de treino dentro de cada semente e as
partições de validação/teste. São três estratégias didáticas, não uma
reprodução de BitNet, BitBop, TinyStories ou modelos comerciais.

```sh
python -m pip install -r requirements.txt
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt -o tinyshakespeare.txt
python laboratorio.py --dados tinyshakespeare.txt --saida resultados-fp32.json
python -m unittest -v test_laboratorio.py
```

O corpus esperado tem SHA-256
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
O JSON registra o digest e sinaliza se difere do Tiny Shakespeare utilizado.
O script funciona com outro arquivo UTF-8, desde que cada partição comporte o
contexto. A experiência registrada usou Python 3.12.14, PyTorch 2.15.0+cpu,
CPU Linux x86-64 e 2 threads.

## Arquitetura e o que não foi ternarizado

- Decoder causal: 2 blocos pre-LayerNorm, largura 48, contexto de 64
  caracteres, 4 cabeças de 12 dimensões, MLP com GELU e expansão ×2.
- Embedding de token + posição absoluta **aprendida**. Os dois são FP32,
  inclusive a normalização final e a tabela de tokens compartilhada com a
  projeção dos logits. Não há RoPE nem senos/cossenos neste experimento.
- Ternarizamos as projeções sem bias **Q/K/V** (uma matriz fundida), **O** e as
  duas matrizes do MLP. A máscara causal e a operação
  `softmax(Q @ K.T / sqrt(12)) @ V` continuam em float, como ativações,
  conexões residuais, normalizações e loss. Portanto Q, K e V resultantes
  não são trits. A opção `--a8` simula entradas A8 nas projeções ternárias,
  mas está **desligada** nos números principais.
- 43.584 posições equivalentes sem contar escalas; 36.864 ficam nas projeções
  do corpo (84,58%). No modo direto há oito escalas escalares adicionais.

## Três treinos

| Modo | Peso que entra em cada projeção | Estado que persiste entre passos |
|---|---|---|
| `float` | Matriz FP32 | Parâmetros FP32 e AdamW |
| `ste` | `s × clip(round(W/s), -1, +1)`, com `s = média(abs(W))` | Peso latente FP32 e AdamW; backward usa identidade em vez da derivada do arredondamento |
| `direto` | `exp(log_escala) × q`, com `q` ternário | 4 trits por byte, um momento BF16 por posição e escala FP32 por projeção; sem matriz-mestra latente |

Na variante direta, o tensor float de trits existe temporariamente para o
autograd e o produto usa `F.linear`, não um kernel de inferência int2.
Depois do backward, atualizamos a média móvel do gradiente negativo, dividida
pela escala; calculamos RMS por linha e fazemos no máximo um movimento
`-1 ↔ 0 ↔ +1` por passo. O limiar para chegar a zero é 2 RMS e para sair é
2,75 RMS. As posições que mudam limpam seu momento. O estado das outras partes
do modelo e das escalas usa AdamW. No modo STE, a escala é derivada dos pesos
latentes a cada forward e não recebe gradiente próprio. Essas receitas são
diferentes por construção; mesma quantidade de dados não significa
hiperparâmetros otimizados de forma independente.

A alocação persistente contabilizada no corpo direto é 9.216 B dos trits e
73.728 B do momento, além de 32 B das oito escalas FP32. Os pesos-mestres
FP32 do corpo STE, isoladamente, somam 147.456 B; os dois momentos do AdamW
somam mais 294.912 B. Esses números são **contagem de tensores por dtype**
(excluem cabeça, escalas de ativação, temporários, metadados/contadores e
outros estados), não RAM/VRAM de pico e não throughput. O momento do modo
direto é um buffer não persistente no `state_dict`: este código não é uma
implementação de checkpoint/retomada de treino. Os 2 bits armazenados por trit
não são iguais a `log2(3) ≈ 1,585` bits de capacidade por trit uniforme.

## Protocolo de comparação

Corpus contíguo 80/10/10, sem janelas cruzando as partições. O vocabulário
(65 caracteres do treino + desconhecido) é ajustado só no treino.
Avaliação em 96 janelas não sobrepostas no início de cada partição separada
(6.144 caracteres-alvo por split); o modelo não vê o teste antes da avaliação
final de cada execução. As variantes recebem 400 passos × 16 sequências
× 64 alvos, ou 409.600 alvos por execução. AdamW tem LR 0,002 e weight decay
zero; o controlador de flips/escala é o diferencial da receita direta.
Compare o NLL por caractere (nats), a perplexidade `exp(NLL)` e os bits por
caractere `NLL/ln(2)`. A perplexidade aqui é **por caractere**, não comparável
diretamente com perplexidade por token BPE.

| Teste (3 sementes) | NLL médio | DP amostral | exp(NLL médio) |
|---|---:|---:|---:|
| Float | 2,7350 | 0,0186 | 15,41 |
| STE | 2,8989 | 0,0423 | 18,15 |
| Direto | 3,5913 | 0,0213 | 36,28 |

Float saiu melhor neste teste; o STE perdeu menos qualidade que a receita
direta. Ainda assim, a variante direta aprende elementos FP32/escala e
muda alguns trits durante a execução. As curvas e os histogramas estão no
JSON. Uma única configuração em um decoder pequeno treinado por poucos
passos não confirma/esconde uma propriedade geral de Transformers ou do
BitBop. O relatório original usa outra arquitetura, dados e orçamento.

## Referências primárias

- [BitNet b1.58, Ma et al.](https://arxiv.org/abs/2402.17764): grade ternária e normalização absmean.
- [BitBop, implementação e relatório técnico](https://github.com/ValerioDolci/bitbop/tree/7f39d5e352b9884c1200ae8f48f17645d4fb4e19): empacotamento e atualização por flips. A nossa implementação usa uma versão didática dessas ideias.
- [Tiny Shakespeare no char-rnn](https://github.com/karpathy/char-rnn/tree/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare).

## Material editorial

- [Artigo ilustrado](artigo.md) e [rascunho do post](post-linkedin.md).
- [Resultados das nove execuções](resultados.json), com métricas por semente.

- [Continuação: limiar fixo original, adaptativo e fixo baixo](../33-limiares-ternarios/) (18 treinos pareados).
