# O que mostrar primeiro? Recomendação com MovieLens 100K

Laboratório em CPU para comparar três listas de **dez filmes**: popularidade (referência), filtragem colaborativa item-item (ItemKNN) e fatoração com embeddings em PyTorch (BPR). Os dois últimos usam comportamento de usuários, não ficha técnica do filme.

## Execute

Python 3.12 é a versão de referência. No Linux, para instalar apenas o PyTorch CPU:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v
python recommend.py --zip data/ml-100k.zip --download --out minha-execucao.json
```

Em macOS/Windows, use o [instalador oficial do PyTorch](https://pytorch.org/get-started/locally/) para a sua plataforma ou `python -m pip install -r requirements.txt`. No PowerShell, ative o ambiente com `.venv\Scripts\Activate.ps1`. Você também pode [baixar o ZIP oficial](https://grouplens.org/datasets/movielens/100k/) à parte e rodar sem `--download`. A instalação de dependências e o download inicial precisam de rede; os testes utilizam apenas dados sintéticos. O script só lê `u.data` dentro do ZIP, sem extrair ou ler dados demográficos. A [execução de referência](resultados.json) inclui o SHA-256 do ZIP, versões e métricas agregadas; não inclui histórico de nenhum usuário.

## Protocolo sem olhar o futuro

1. Ordene os timestamps globalmente para definir um corte próximo de 80/20. Dados anteriores treinam; o instante do corte e o que vier depois servem para teste. Empates na fronteira ficam juntos. Resultaram 79.999/20.001 avaliações, com corte **07/03/1998 às 02:21:09 UTC**. Há 751 usuários e 1.616 filmes no treino.
2. Neste laboratório, nota de 4 ou 5 indica relevância binária. A recomendação é uma fotografia no corte: cada usuário recebe uma lista, sem atualizar o perfil com eventos do teste. Os três modelos pontuam o mesmo **catálogo completo observado no treino**, sem redução de candidatos por sorteio; todas as avaliações anteriores do usuário, inclusive notas baixas, são excluídas da lista.
3. Popularidade conta as avaliações positivas no treino. ItemKNN calcula cosseno de colunas filme–usuário binárias, mantém até 40 vizinhos por filme e soma a similaridade aos filmes com nota positiva do perfil. O BPR aprende vetores de 32 dimensões para usuário e filme por produto escalar, com `-logsigmoid(s_positivo - s_não_observado)` e regularização. Itens não observados pelo usuário no treino são amostrados apenas no treinamento BPR; não são negativos comprovados. Os hiperparâmetros ficam fixos, sem ajuste pelo resultado final.
4. Usuário **com histórico** já deixou alguma avaliação antes do corte. Usuário **sem histórico** ainda não aparece no treino, e tanto ItemKNN quanto BPR retornam explicitamente a mesma lista de popularidade. O mesmo fallback vale se o usuário tem histórico, mas nenhum item positivo no treino. Não usamos o primeiro clique ou avaliação do teste como se já existisse.

## Como ler as métricas

- **Recall@10** = positivos encontrados no top 10 ÷ total de positivos daquele usuário no teste. Mede quanto daquilo que interessava chegou à lista.
- **NDCG@10** = DCG observado ÷ DCG ideal. Cada acerto no rank 1 vale 1; no rank 2 vale 1/log₂(3) ≈ 0,631; no rank 10 vale 1/log₂(11) ≈ 0,289. O ideal coloca os acertos nas primeiras posições, até o limite de dez.
- Relatamos média por usuário (macro), separada por coorte e apenas entre quem tem ao menos um positivo no teste. A métrica principal conta **todos** os positivos do teste, mesmo os que ficaram indisponíveis; um usuário sem nenhum positivo elegível recebe zero. A variante no JSON chamada `rankable_only` mede só alvos elegíveis e só inclui usuários com pelo menos um desses alvos. A cobertura indica qual fração dos alvos seria alcançável nesse catálogo e com essa máscara.

## Resultados de referência

| Coorte (usuários avaliados) | Modelo | Recall@10 | NDCG@10 |
|---|---|---:|---:|
| Com histórico (98) | Mais populares | 0,1000 | 0,1533 |
| Com histórico (98) | ItemKNN | 0,0622 | 0,1245 |
| Com histórico (98) | PyTorch BPR (média de 3 sementes) | 0,0855 | 0,1383 |
| Sem histórico (192) | Os três usam mais populares | 0,0745 | 0,3305 |

Com histórico, 1.571 de 1.612 positivos eram elegíveis (97,46%); sem histórico, 9.637 de 9.691 (99,44%). A popularidade venceu **neste corte e com estas configurações**, não em geral. O empate entre modelos na segunda coorte é efeito da mesma estratégia de fallback, não três modelos capazes de personalizar. Não leia o NDCG maior de uma coorte como melhora causada pela falta de histórico: são grupos distintos, com listas elegíveis e volumes de alvos diferentes.

MovieLens contém **avaliações registradas**, não um log completo de impressões e cliques. Um filme não avaliado não é necessariamente desagradável, e o recorte inclui usuários que acumularam pelo menos 20 avaliações no conjunto original. Portanto o resultado não estima retenção/receita nem representa todo novo usuário de streaming. Num projeto real, eu combinaria sinais de exposição, dados de catálogo, avaliação temporal em múltiplas janelas e um teste A/B para medir efeito no produto. Para dev, o ItemKNN denso aqui foi escolhido por legibilidade; grandes catálogos pedem esparsidade ou busca aproximada.

## Fontes e uso dos dados

- F. Maxwell Harper e Joseph A. Konstan (2015). _The MovieLens Datasets: History and Context_. ACM TiiS. [DOI 10.1145/2827872](https://doi.org/10.1145/2827872). Dados de pesquisa: [GroupLens, MovieLens 100K](https://grouplens.org/datasets/movielens/100k/). Confira [as condições](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt), que restringem redistribuição e uso comercial sem autorização.
- Rendle et al. (2009). _BPR: Bayesian Personalized Ranking from Implicit Feedback_. [Artigo](https://arxiv.org/abs/1205.2618).
- [PyTorch: `nn.Embedding`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html).
