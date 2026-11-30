# LoRA em PyTorch: pesos congelados, comportamento pode mudar

O laboratório separa dois sentidos de preservar conhecimento:
recuperar exatamente o modelo-base ao desligar o adaptador e continuar
acertando a tarefa antiga **com** o adaptador ligado.

```bash
python -m pip install -r requirements.txt
python laboratorio.py --saida resultados.json
python -m unittest -v test_laboratorio.py
```

O código roda em CPU, sem dados ou checkpoints externos. Execução registrada:
PyTorch 2.15.0+cpu, Python 3.12.14, Linux x86-64, duas threads. O resultado
usa três sementes de treino (11, 23, 37), sem selecionar checkpoints pela
validação. Para testar o fluxo rapidamente, rode com `--smoke --seeds 11
--base-passos 2 --ft-passos 2`; esse teste não pretende aprender as tarefas.

## Protocolo

Todas as 10.000 tuplas possíveis de quatro dígitos são embaralhadas uma vez
com a semente 2026 e separadas em 8.000 de treino, 1.000 de validação e
1.000 de teste. Nenhuma tupla se repete entre partições, nem trocando a
instrução. Cada prompt tem seis tokens: `[instrução, a, b, c, d, SEP]`.
Instrução `0` pede `a` (antiga); instrução `1` pede `d` (nova). A
instrução nova não apareceu nessa posição no treino da base, mas o token
`1` já existia e foi visto como conteúdo. Todos os prompts compartilham
o mesmo vocabulário de 11 tokens. Exemplo: para `[4, 2, 8, 7]`, a resposta
antiga é 4 e a nova é 7. A loss supervisiona só a próxima previsão após
`SEP`; exact match compara o argmax dessa posição com o dígito correto.
Não é uma avaliação de geração em texto natural.

O decoder tem dois blocos causais pre-LayerNorm, dimensão 32, quatro
cabeças, posições absolutas aprendidas e MLP com expansão ×2. Treinamos
a base somente na tarefa antiga: 250 passos, batch 64 (16.000 amostras
com reposição). Cada ajuste começa da mesma base por semente, recebe a
mesma sequência de 11.520 exemplos novos e usa 180 passos, AdamW com LR
0,003 e sem weight decay. O braço replay acrescenta 16 exemplos antigos
de treino por passo (2.880 amostras extras; 20% da mistura): mesmo
número de passos e exposição a exemplos novos, **não** mesmo total de
exemplos ou FLOPs. Isso não testa se replay ajuda mais LoRA que ajuste
completo, pois não há braço full com replay.

## Adaptador

Só Q e V, em ambos os blocos, ganham LoRA. Congelamos todos os parâmetros
originais, inclusive K/O, MLP, embeddings, posição, cabeça e normas.
Para uma matriz W de saída × entrada:

- `A` tem forma r × entrada; `B`, saída × r.
- `delta = (alpha/r) × (B @ A)`; no forward usamos dois produtos menores
  sem construir a matriz delta inteira.
- `A` inicia com Kaiming uniforme; `B` inicia em zero, então a contribuição
  começa em zero. Usamos r=4, alpha=8 (multiplicador 2).
- Cada Q/V 32×32 ganha 256 parâmetros treináveis; são quatro projeções e
  1.024 parâmetros, **5,44% dos 18.816 totais com adaptadores**. O ajuste
  completo treina os 17.792 parâmetros da base. Parâmetros treináveis
  menores não garantem a mesma vantagem em tempo ou memória de pico.

Modo OFF retorna exatamente o caminho original do módulo. Após treinar,
comparamos os tensores-base individualmente, registramos SHA-256 do estado
base e usamos `torch.equal` em todos os logits das 2.000 sequências de
teste (1.000 por tarefa, todos os tokens e classes). Não fundimos as
matrizes neste experimento.

## Resultado em teste

Média de três sementes, por tarefa:

| Modo | Antiga | Nova | Queda antiga vs base |
|---|---:|---:|---:|
| Base | 100,0% | 9,5% | 0,0 pp |
| Ajuste completo, só tarefa nova | 9,5% | 100,0% | 90,5 pp |
| LoRA ligado, só tarefa nova | 13,3% | 100,0% | 86,7 pp |
| LoRA desligado | 100,0% | 9,5% | 0,0 pp |
| LoRA ligado, com replay | 93,0% | 98,3% | 7,0 pp |
| LoRA com replay, desligado | 100,0% | 9,5% | 0,0 pp |

Pesos-base e logits OFF permaneceram idênticos nas três sementes, nos
dois braços LoRA. A base acerta 9,5% da nova tarefa porque nesses pares
o primeiro e o último dígitos coincidem. O replay foi o melhor
compromisso nesta tarefa didática com dados adicionais; não garante
retenção em um LLM de produção. O JSON guarda exact match, loss,
contagens, auditoria e dispersão por semente.

Referência: [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).

## Material editorial

[Artigo ilustrado](artigo.md) · [Rascunho do post](post-linkedin.md) · [Resultados por semente](resultados.json).
