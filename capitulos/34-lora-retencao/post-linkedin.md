LoRA congela os pesos originais. Isso significa que o modelo não esquece nada?

Desligar o adaptador recupera a base. Com ele ligado, a tarefa nova ainda pode atrapalhar a antiga. Para separar as duas coisas, treinei um mini Transformer em PyTorch, acrescentei uma segunda habilidade e testei as duas em exemplos que ele não viu.

No teste, LoRA só com a tarefa nova acertou 100,0% nela, mas a antiga caiu para 13,3%. Desligar o adaptador restaurou os logits originais bit a bit. Ao misturar exemplos antigos no treino (replay), chegamos a 93,0% na tarefa antiga e 98,3% na nova. São três sementes num experimento sintético, não uma promessa para qualquer LLM.

No artigo, mostro onde entram as matrizes A e B, como conferir se a base ficou intacta e quando vale usar replay ou ligar o adaptador só para a tarefa certa.

Código: https://github.com/vanedaltro/ml_rl_robotics/tree/main/capitulos/34-lora-retencao
Artigo: https://www.linkedin.com/pulse/lora-na-pr%25C3%25A1tica-como-ensinar-uma-tarefa-nova-sem-o-santos-daltro-bhojf/

#LoRA #FineTuning #PyTorch #MachineLearning #Transformers
