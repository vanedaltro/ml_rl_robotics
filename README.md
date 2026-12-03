# Machine Learning, PyTorch e robótica

Código que acompanha a série de artigos de Vânia Daltro. Os capítulos avançam de MLPs e CNNs à atenção, Transformers e Vision Transformers, com laboratórios de visão e exemplos de simulação quando indicado.

## Comece aqui

Use um ambiente virtual com Python 3.11 ou 3.12. Os exemplos curtos dos capítulos 7 a 12 usam apenas PyTorch; os laboratórios anteriores podem precisar de TorchVision, dados externos ou MuJoCo. Leia as instruções de cada capítulo antes do treino.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1
python capitulos/09-autoatencao/demo.py
python capitulos/12-vision-transformers/vit.py
```

No PowerShell, ative o ambiente com `.venv\Scripts\Activate.ps1`. Os exemplos curtos rodam em CPU sem baixar datasets. A primeira instalação das bibliotecas precisa de rede.

## RL em 5 minutos

A [trilha de Reinforcement Learning](rl-em-5-minutos/) reúne 15 laboratórios executáveis, do [GridWorld em Python puro](rl-em-5-minutos/01-introducao/) a PPO, aprendizado multiagente e locomoção simulada. O [validador da trilha](rl-em-5-minutos/validar.py) roda os testes e uma demonstração curta de cada capítulo.

**Capítulo bônus:** [Gymnasium e MuJoCo, da física ao primeiro PPO](rl-em-5-minutos/bonus-mujoco-gymnasium/). Experimente um ambiente pronto, crie o seu em MJCF e treine em CPU.

## Robótica com rodas

[Série com oito episódios e quatro extras](robotica-com-rodas/): modelagem em MJCF, Gymnasium, PPO, robustez em simulação e um comparativo de PID, LQR, MPC e PPO. Cada laboratório tem código e testes.

## Extras

- [Lean 4: provas verificáveis](extras/lean-4/). Cinco provas em Lean puro, auditoria de axiomas e um teste negativo.

## Capítulos

| Nº | Código e instruções | Artigo |
| --- | --- | --- |
| 01 | [Do MLP à CNN](capitulos/01-mlp-cnn/) | [LinkedIn](https://www.linkedin.com/pulse/pytorch-na-pr%C3%A1tica-do-mlp-%C3%A0-cnn-rumo-vis%C3%A3o-para-santos-daltro-vojfe/) |
| 02 | [BatchNorm, LayerNorm, pooling, losses e otimizadores](capitulos/02-normalizacao-pooling/) | [LinkedIn](https://www.linkedin.com/pulse/pytorch-normaliza%C3%A7%C3%A3o-pooling-otimizadores-e-sa%C3%ADdas-em-santos-daltro-zar3e/) |
| 03 | [ResNet e gradientes](capitulos/03-resnet/) | [LinkedIn](https://www.linkedin.com/pulse/resnet-na-pr%C3%A1tica-por-que-o-gradiente-some-e-um-muda-santos-daltro-rqtse/) |
| 04 | [Caligrafia, LSTM, GRU e atenção](capitulos/04-caligrafia/) | [LinkedIn](https://www.linkedin.com/pulse/da-caligrafia-ao-ascii-lstm-gru-e-aten%C3%A7%C3%A3o-em-pytorch-santos-daltro-pbmae/) |
| 05 | [Generalização e regularização](capitulos/05-generalizacao/) | [LinkedIn](https://www.linkedin.com/pulse/generaliza%C3%A7%C3%A3o-em-pytorch-quando-o-modelo-tira-10-e-na-santos-daltro-3iqne/) |
| 06 | [Autoencoders e VAEs](capitulos/06-autoencoders-vae/) | [LinkedIn](https://www.linkedin.com/pulse/autoencoders-e-vaes-em-pytorch-da-reconstru%C3%A7%C3%A3o-%C3%A0-de-santos-daltro-n7vue/) |
| 07 | [YOLO, U-Net e losses de segmentação](capitulos/07-deteccao-segmentacao/) | [LinkedIn](https://www.linkedin.com/pulse/da-imagem-%C3%A0-decis%C3%A3o-yolo-u-net-e-losses-vis%C3%A3o-santos-daltro-kb9ce/) |
| 08 | [Convolução, stride, padding e MaxPool](capitulos/08-cnns/) | [LinkedIn](https://www.linkedin.com/pulse/cnns-por-dentro-como-calcular-convolu%C3%A7%C3%A3o-stride-e-santos-daltro-v4xne/) |
| 09 | [Q, K e V à mão e em PyTorch](capitulos/09-autoatencao/) | [LinkedIn](https://www.linkedin.com/pulse/da-caligrafia-%C3%A0-autoaten%C3%A7%C3%A3o-q-k-e-v-calculados-m%C3%A3o-santos-daltro-tco1e/) |
| 10 | [Tokens, embeddings e posições](capitulos/10-tokens-embeddings/) | [LinkedIn](https://www.linkedin.com/pulse/antes-do-transformer-como-texto-e-pixels-viram-tokens-santos-daltro-jxzne/) |
| 11 | [Transformer original e as três famílias](capitulos/11-transformers/) | [LinkedIn](https://www.linkedin.com/pulse/transformers-por-dentro-do-paper-ao-primeiro-modelo-em-santos-daltro-enfse/) |
| 12 | [Vision Transformer em CPU](capitulos/12-vision-transformers/) | [LinkedIn](https://www.linkedin.com/pulse/vision-transformers-na-pr%C3%A1tica-um-vit-do-zero-em-santos-daltro-bvvve/) |
| 13 | [Embeddings, variedades e distâncias](capitulos/13-embeddings-manifolds/) | [LinkedIn](https://www.linkedin.com/pulse/antes-do-umap-embeddings-manifolds-e-geometria-dos-santos-daltro-pieve/) |
| 14 | [PCA, UMAP, PaCMAP e TriMap](capitulos/14-pca-umap-pacmap-trimap/) | [LinkedIn](https://www.linkedin.com/pulse/de-pca-pacmap-como-comparar-quatro-mapas-dos-mesmos-santos-daltro-rmzqe/) |
| 15 | [Cadeias de Markov e MDPs](capitulos/15-markov-mdp/) | [LinkedIn](https://www.linkedin.com/pulse/cadeias-de-markov-e-mdps-prever-chuva-decidir-rota-um-santos-daltro-jjh5e/) |
| 16 | [Quantização em PyTorch: INT8, INT4 e pesos ternários](capitulos/16-quantizacao/) | [LinkedIn](https://www.linkedin.com/pulse/quantiza%25C3%25A7%25C3%25A3o-na-pr%25C3%25A1tica-do-mlp-aos-llms-com-pesos-em-santos-daltro-0iuqe/) |
| 17 | [Pesos ternários estritos e com escala](capitulos/17-pesos-ternarios/) | [LinkedIn](https://www.linkedin.com/pulse/e-se-cada-peso-s%25C3%25B3-pudesse-ser-1-0-ou-um-laborat%25C3%25B3rio-em-santos-daltro-btsje/) |
| 18 | [Mixture of Experts em PyTorch](capitulos/18-mixture-of-experts/) | [LinkedIn](https://www.linkedin.com/pulse/mixture-experts-na-pr%25C3%25A1tica-um-transformer-que-escolhe-santos-daltro-o1n3e/) |
| 19 | [Avaliação de modelos sem vazamento](capitulos/19-avaliacao-sem-vazamento/) | [LinkedIn](https://www.linkedin.com/pulse/avalia%25C3%25A7%25C3%25A3o-sem-vazamento-por-que-100-teste-pode-n%25C3%25A3o-em-santos-daltro-ww4je/) |
| 20 | [Treino de um mini Transformer causal](capitulos/20-transformer-treino/) | [Artigo](https://www.linkedin.com/pulse/cap%25C3%25ADtulo-20-treinando-um-mini-transformer-causal-do-santos-daltro-pf3he/) · [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7532039543923847170/) |
| 21 | [Da previsão à decisão na robótica](capitulos/21-previsao-a-decisao/) | [Artigo](https://www.linkedin.com/pulse/da-previs%C3%A3o-%C3%A0-decis%C3%A3o-um-rob%C3%B4-de-brinquedo-em-pytorch-santos-daltro-julke/) · [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7532041826900283392/) |
| 23 | [PyTorch distribuído e inferência](capitulos/23-pytorch-distribuido/) | [LinkedIn](https://www.linkedin.com/pulse/pytorch-distribu%C3%ADdo-na-pr%C3%A1tica-v%C3%A1rias-gpus-duas-e-santos-daltro-gjxqe/) |
| 24 | [Fine-tuning e esquecimento catastrófico](capitulos/24-fine-tuning/) | [LinkedIn](https://www.linkedin.com/pulse/fine-tuning-sem-esquecer-do-mlp-aos-adapters-de-llms-santos-daltro-bv2se/) |
| 25 | [Destilação, dados sintéticos e edição de pesos](capitulos/25-destilacao-e-edicao/) | [LinkedIn](https://www.linkedin.com/pulse/como-um-modelo-pequeno-aprende-com-grande-destila%C3%A7%C3%A3o-e-santos-daltro-fhvve/) |
| 26 | [Calibração, mudança de distribuição e abstenção](capitulos/26-calibracao-e-abstencao/) | [LinkedIn](https://www.linkedin.com/pulse/quando-o-modelo-deve-dizer-n%C3%A3o-sei-calibra%C3%A7%C3%A3o-imagens-santos-daltro-ujexe/) |
| 27 | [Matemática do backpropagation em NumPy](capitulos/27-matematica-backpropagation/) | [LinkedIn](https://www.linkedin.com/pulse/do-s%C3%ADmbolo-ao-c%C3%B3digo-matem%C3%A1tica-backpropagation-antes-santos-daltro-wesbe/) |

| 28 | [ML clássico: regressão logística, boosting e MLP para fraude sintética](capitulos/28-ml-classico-fraude/) | [Artigo](https://www.linkedin.com/pulse/fraude-em-dados-tabulares-regress%C3%A3o-log%C3%ADstica-ou-mlp-santos-daltro-lbijf/) · [Post](https://www.linkedin.com/feed/update/urn:li:activity:7533016970691174400/) |
| 29 | [Qualidade dos dados e monitoramento de ML em produção](capitulos/29-monitoramento-producao/) | [Artigo](https://www.linkedin.com/pulse/monitoramento-de-ml-em-produ%C3%A7%C3%A3o-quando-investigar-ou-santos-daltro-il10f/) · [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7533125744835870720/) |
| 30 | [Backpropagation de uma CNN do zero](capitulos/30-cnn-backpropagation/) | [Artigo](https://www.linkedin.com/pulse/backpropagation-de-uma-cnn-do-zero-pixel-ao-gradiente-santos-daltro-o7snf/) · [Post](https://lnkd.in/p/d4j_E5iK) |
| 31 | [Do modelo treinado à API: antifraude e churn](capitulos/31-modelo-api/) | [Artigo](https://www.linkedin.com/pulse/do-modelo-treinado-%C3%A0-api-antifraude-em-python-e-rust-santos-daltro-jfcnf/) · [Post](https://lnkd.in/p/dcEPqDXt) |
| 32 | [Mini Transformer ternário: float, STE e treino direto](capitulos/32-transformer-ternario/) | [Artigo](https://www.linkedin.com/pulse/um-transformer-consegue-aprender-s%25C3%25B3-com-1-0-e-santos-daltro-uhfkf/) · [Post](https://lnkd.in/p/dyJM_Ca8) |
| 33 | [Limiar de treino ternário: fixo ou adaptativo?](capitulos/33-limiares-ternarios/) | [Experimento e resultados](capitulos/33-limiares-ternarios/README.md) |
| 34 | [LoRA em PyTorch: adaptação e retenção](capitulos/34-lora-retencao/) | [Artigo](https://www.linkedin.com/pulse/lora-na-pr%25C3%25A1tica-como-ensinar-uma-tarefa-nova-sem-o-santos-daltro-bhojf/) · [Post](https://lnkd.in/p/dtZecDCw) |
| 35 | [Causalidade, A/B e uplift no churn](capitulos/35-churn-uplift/) | [Artigo](https://www.linkedin.com/pulse/quem-vale-pena-tentar-reter-causalidade-testes-ab-e-santos-daltro-dglzf/) · [Post](https://lnkd.in/p/dMFyppm5) |
| 40 | [Otimização bayesiana com dados do ONS](capitulos/40-otimizacao-bayesiana-ons/) | [Artigo](https://www.linkedin.com/pulse/otimiza%25C3%25A7%25C3%25A3o-bayesiana-na-pr%25C3%25A1tica-qual-modelo-vale-pena-santos-daltro-tbeff/) · [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7533866634961358848/) |
| 42 | [Recomendação com MovieLens: popularidade, ItemKNN e PyTorch](capitulos/42-recomendacao-movielens/) | A publicar |

Resultados de laboratórios sintéticos e tempos de execução dependem da configuração e não são métricas de produção. O repositório não inclui bases externas. Os pesos do carrinho-pêndulo são a exceção documentada no episódio 8. Veja a [licença MIT](LICENSE) para o código; datasets de terceiros têm condições próprias.
