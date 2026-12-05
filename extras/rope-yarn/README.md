# RoPE e YaRN no mini Transformer: posição não é tamanho de janela

Continuação do [laboratório de KV cache](../kv-cache) e do [mini Transformer causal original](../../capitulos/20-transformer-treino). Comparamos RoPE puro, interpolação posicional e YaRN no mesmo checkpoint. Não é uma reprodução do DeepSeek nem uma avaliação de um LLM.

## Rodar

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m unittest -v
python rope_yarn.py --steps 800 --n 256 --seeds 7 13 23 --out resultados.json
```

- CPU x86-64, uma thread, PyTorch 2.15.0+cpu, 10.048 parâmetros. As decisões de desenho abaixo estão explicitadas no script; outra versão/backend pode alterar o arredondamento e o treino.
- Um bloco causal, quatro cabeças de 8 canais, MLP e conexões residuais, como no mini Transformer anterior. Retiramos a tabela de posições e giramos Q/K. Cada token de registro soma embeddings de conteúdo de chave e valor. O último token é uma consulta com a chave e um marcador, não contém a resposta. O head final classifica um entre oito valores.
- Treino com sequências de 9 a 32 tokens, no máximo 31 de distância entre registro e consulta. Três seeds, 800 passos por seed, 64 exemplos por passo. Treinamos só com RoPE puro.
- Avaliação com 32, 64 e 128 tokens. As três variantes recebem as mesmas 256 entradas por célula, reaproveitadas pelas três sementes. Para cada distância presente em várias janelas, as menores são sufixos exatos das maiores: só entram mais distratores antes do sufixo. Cada prompt tem uma única chave-alvo; distratores podem repetir outras chaves. Acaso uniforme: 12,5%.
- Interpolação posicional: frequencies ÷ 4. YaRN: rampa em função das rotações no intervalo original (α=1, β=4, limiares didáticos), frequências preservadas/interpoladas e logits reescalados. Fator ×4 nas duas extensões, inclusive no teste de 32, para medir o efeito de escolher uma escala fixa para a sessão. Nenhuma das extensões foi retreinada.
- O arquivo de resultados guarda acertos e entropia cruzada por comprimento/distância/seed. Os 768 resultados por célula são três modelos avaliados sobre os mesmos 256 prompts; não significam 768 prompts independentes.
- A paridade compara todos os logits em 128 tokens completos contra cache com prefill de 21, decode de 1 e blocos de 13 e 93. A configuração rotativa fica fixa. Isso verifica implementação, não acurácia.

## Resultado principal

Janela de 128 e distância de 120: RoPE 257/768 (33,46%), interpolação 744/768 (96,88%) e YaRN 755/768 (98,31%). Na janela de 32 e distância 4, os respectivos acertos foram 99,74%, 99,48% e 98,96%. O maior erro absoluto com/sem cache foi 2,86 × 10⁻⁶. As duas extensões ajudaram no teste longo; a vantagem pequena de YaRN sobre interpolação nessa célula não prova superioridade geral. Esse experimento não separa o efeito das frequências do efeito da escala dos logits.

Referências: [RoFormer](https://arxiv.org/abs/2104.09864) · [YaRN](https://arxiv.org/html/2309.00071) · [DeepSeek-V2 §3.1.4](https://arxiv.org/html/2405.04434#S3.SS1.SSS4).
