O que acontece com a atenção de um Transformer quando os pesos só podem usar −1, 0 ou +1?

A posição dos tokens, a máscara causal e o softmax continuam. A restrição entra nas matrizes das projeções, e há uma diferença importante entre usar valores ternários na ida e também atualizar os pesos sem guardar uma cópia float.

No capítulo 32 da nossa série, treinamos do zero três versões do mesmo mini Transformer em PyTorch: float, ternário com STE e ternário direto. Com três sementes pareadas, a perplexidade média de teste foi 15,4 (float), 18,2 (STE) e 36,3 (direto). O modelo direto aprendeu, mas ficou atrás nesse orçamento.

O artigo traz o diagrama de Q/K/V, onde entra a informação de posição e como reproduzir a comparação.

Código: https://github.com/vanedaltro/ml_rl_robotics/tree/main/capitulos/32-transformer-ternario
Artigo: [inserir a URL do artigo após publicar]

#PyTorch #MachineLearning #Transformers #Quantizacao #LLM
