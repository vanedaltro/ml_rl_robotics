# Quando os trits param de mudar: limiar fixo versus adaptativo

Esta ablação continua o [capítulo 32](../32-transformer-ternario/) e reutiliza
seu decoder PyTorch e sua regra de flips. Só a política dos dois limiares
muda. Todas as variantes usam trits empacotados, escala por matriz e
momento BF16, sem matriz-mestra contínua. As ativações continuam FP32.

## Experimento

O comparativo usa a mesma arquitetura, mesmas partições contíguas 80/10/10
de Tiny Shakespeare, mesmas janelas por semente e 400 passos × 16 sequências
× 64 caracteres-alvo = **409.600 alvos de treino por execução**. O teste
mede NLL em 6.144 caracteres-alvo não sobrepostos; menor é melhor. As
sementes 11, 23, 37 reexecutam o braço de referência do capítulo 32. As
sementes 53, 67, 79 repetem a comparação com inicializações e amostras de
treino diferentes, mas o mesmo texto de teste. Nenhuma escolha do controlador
usa NLL de validação ou rótulos de teste.

| Braço | Chegar a zero (RMS) | Sair de zero (RMS) | Política |
|---|---:|---:|---|
| Fixo original | 2,00 | 2,75 | Limiar do capítulo 32 |
| Adaptativo | começa 2,00 | começa 2,75 | Usa apenas a atividade de flips |
| Fixo baixo | 1,10 | 1,5125 | Aplica o piso do adaptativo desde o início |

A cada bloco **não sobreposto de 25 passos**, o braço adaptativo calcula a
fração média de posições que mudaram de trit por passo. Abaixo de **0,01%**
(≈3,69 flips/passo nas 36.864 posições), multiplica ambos os limiares por
0,90 para o passo seguinte, sem descer de 55% dos limiares originais. A
política só reduz, não aumenta os limiares. Um evento de flip conta uma
mudança `-1 ↔ 0 ↔ +1` em uma posição num passo; a mesma posição pode
contribuir mais de uma vez ao total. O roteiro foi congelado antes das
execuções deste comparativo, mas a hipótese surgiu da inatividade de
trits já observada no capítulo 32.

## Execute

```bash
python -m pip install -r requirements.txt
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt -o tinyshakespeare.txt
python ablar.py --dados tinyshakespeare.txt --saida resultados.json
python -m unittest -v test_ablar.py
```

O script procura a pasta irmã `32-transformer-ternario`; fora dessa
estrutura, use `--base CAMINHO` no CLI e `BASE_CAP32=CAMINHO` nos testes.
Os resultados registram o hash do arquivo de código efetivamente usado e
do corpus. A base de referência é o [commit 9c011b9](https://github.com/vanedaltro/ml_rl_robotics/tree/9c011b939813527fe6255f5259c044dc9559a2b0/capitulos/32-transformer-ternario).

A NLL média e as diferenças por semente são descritivas. Este é um único
corpus reciclado, orçamento curto e um controlador didático, não uma
avaliação independente de todas as políticas de limiar. Não medimos
latência, memória de pico ou throughput, não usamos kernel int2 e não
reproduzimos o treinamento do BitBop original. Comparar eventos de flip
ajuda a investigar o mecanismo, mas mais flips por si sós não demonstram
ganho de qualidade.

## Resultados

Execução CPU com PyTorch 2.15.0+cpu (18 treinos: seis sementes por
braço). As três sementes originais reproduziram exatamente o NLL e a
contagem de flips do capítulo 32 no braço fixo.

| Braço | NLL de teste médio ± DP amostral | exp(NLL médio) | Eventos de flip (média de 6) |
|---|---:|---:|---:|
| Fixo original | 3,5848 ± 0,0205 | 36,05 | 1.704 |
| Adaptativo | 3,3168 ± 0,0092 | 27,57 | 7.723 |
| Fixo baixo | 3,2579 ± 0,0269 | 25,99 | 13.775 |

O adaptativo melhorou sobre o fixo original em todas as seis sementes
(diferença pareada média de −0,2681 nats/caractere). Porém o fixo baixo
também melhorou em todas as seis (−0,3269 vs original e −0,0589 vs
adaptativo). Todos os adaptativos fizeram seis reduções e chegaram ao piso
após o passo 350 ou 375. No fim, ainda havia pouca atividade: média de
0,17 / 0,33 / 3,00 flips nos últimos dez passos no fixo original,
adaptativo e fixo baixo, respectivamente.

Neste protocolo curto, a evidência aponta para **baixar o limiar**,
não para a superioridade deste controlador adaptativo. Não conclui que
limiares mais baixos são sempre melhores: os níveis testados foram poucos,
ambos os limiares mudaram juntos, e o teste usa o mesmo corpus. Um
experimento futuro pode fixar um novo corpus antes da comparação e
separar efeitos do limiar de entrada e de saída da classe zero.
