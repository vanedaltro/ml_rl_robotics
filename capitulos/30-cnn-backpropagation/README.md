# Backpropagation de uma CNN do zero

Continuação de [Do símbolo ao código](../27-matematica-backpropagation/).
Uma CNN didática é implementada em NumPy puro, do logit ao gradiente dos
pixels, sem autodiferenciação. O PyTorch apenas confere o resultado.
Não é um benchmark de desempenho ou acurácia.

```bash
python -m pip install -r requirements.txt
python cnn.py --saida resultados.json
python -m unittest -v test_cnn.py
```

CPU, sem datasets ou downloads no teste após instalar as dependências. Para
rodar apenas a checagem numérica, instale somente NumPy e use
`python cnn.py --numpy-only`.

## Formas e convenções

| Operação | Saída |
|---|---|
| Entrada NCHW | (2, 2, 6, 6) |
| Conv, dois filtros 3×3, passo 1, sem padding | (2, 2, 4, 4) |
| ReLU | (2, 2, 4, 4) |
| MaxPool 2×2, passo 2 | (2, 2, 2, 2) |
| Flatten | (2, 8) |
| Densa | (2, 3) |
| Entropia cruzada, média no batch | escalar |

- `conv2d` faz correlação cruzada (sem girar o kernel), compatível com
  `torch.nn.functional.conv2d`. No backward, some uma contribuição a cada
  janela que usou aquele pixel ou peso.
- O Jacobiano da ReLU é aplicado como máscara; no zero, escolhemos
  gradiente zero. MaxPool envia o gradiente ao argmax armazenado no
  forward; no empate, escolhe o primeiro máximo em ordem linha-coluna.
- Com entropia cruzada média no lote, a derivada dos logits é
  `(softmax(logits) - one_hot(alvo)) / N`. O fator `1/N` já está nessa
  etapa, então não divida novamente os gradientes dos pesos.
- Para cada coordenada, a diferença central é
  `(L(v+eps) - L(v-eps)) / (2*eps)`. A checagem numérica ignora e contabiliza
  coordenadas quando muda a máscara da ReLU ou o argmax de uma janela ativa
  durante a perturbação. O gradiente manual ainda é comparado com autograd.
- Esses loops e o armazenamento dos argmax tornam o mecanismo visível.
  Não tentam reproduzir a otimização dos kernels de produção.

## Resultado reproduzido

A referência em `resultados.json` foi executada em CPU Apple Silicon, Python
3.13.5, NumPy 2.1.3 e PyTorch 2.9.1. Com seed 42, float64 e passo 1e-5, as
209 coordenadas são verificáveis. Erro absoluto máximo: 2,03e-11 em relação
a diferenças finitas e 1,11e-16 em relação ao autograd. Um passo de SGD com
taxa 0,1 baixa a loss **no próprio lote**; não é evidência de generalização.
