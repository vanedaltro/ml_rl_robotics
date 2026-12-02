# Otimização bayesiana para prever a carga elétrica do ONS

Exemplo da trilha de Machine Learning e Reinforcement Learning. A tarefa é reduzir a MAE da previsão diária para Sudeste/Centro-Oeste (MW médios), sem usar os erros de 2026 para escolher configurações.

[Artigo no LinkedIn](https://www.linkedin.com/pulse/otimiza%25C3%25A7%25C3%25A3o-bayesiana-na-pr%25C3%25A1tica-qual-modelo-vale-pena-santos-daltro-tbeff/) · [Post](https://www.linkedin.com/feed/update/urn:li:ugcPost:7533866634961358848/)

![Ciclo da otimização bayesiana](figuras/01-ciclo.png)

## Reproduzir em CPU

A partir desta pasta, [prepare os dados](FONTE-DADOS.md) e execute os comandos. Referência: Python 3.12.16 em Linux x86-64 (Intel Xeon Platinum 8573C). Não usa PyTorch, GPU nem credenciais.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python laboratorio.py --saida minha-execucao
```

O código verifica o SHA-256 de cada CSV e recusa revisões diferentes. Para o teste automatizado, coloque os três CSVs em `dados/`. Para executar o laboratório com os arquivos em outro local, use `--dados pasta`. Consulte [como obter os dados, a atribuição e os hashes](FONTE-DADOS.md). O exemplo faz análise retrospectiva e supõe disponibilidade das cargas anteriores até D−1; não reconstrói as versões disponíveis em cada data nem mede um serviço de previsão ao vivo.

## Desenho

- Baseline: repetir a carga do mesmo dia da semana anterior, D−7. O boosting de histogramas aprende o resíduo desta previsão. Só usa as últimas 28 cargas, médias e dispersões passadas em janelas 7, 14 e 28, e calendário conhecido de D.
- Espaço fechado: 4 taxas de aprendizado × 4 limites de folhas × 3 mínimos de amostras por folha × 3 números de iterações = 144 candidatos. Mesma grade e mesmo orçamento para ambos.
- Cada tentativa ajusta três modelos independentes para abril–junho, julho–setembro e outubro–dezembro de 2025, sempre treinando apenas nas datas anteriores ao respectivo bloco. O objetivo é MAE de todos os dias de validação juntos (275 alvos). Os dados históricos de um dia já observado podem alimentar a janela de um dia seguinte, inclusive dentro de um mesmo bloco; os pesos do modelo não são atualizados dentro do bloco.
- Cinco sementes pareadas (11, 23, 42, 73, 101). Cada método avalia 12 candidatos únicos por semente; os quatro iniciais coincidem dentro de cada par. Sementes mudam a ordem/aquecimento, não os dados de teste, recursos ou sementes do regressor.
- Busca aleatória continua pela permutação. Busca bayesiana ajusta um processo gaussiano com kernel Matérn fixo (ν=2,5; escala 0,45), um modelo barato da relação hiperparâmetros → MAE. Coordenadas logarítmicas normalizadas em [0,1]; escore normalizado internamente no GP; `optimizer=None`; `alpha=1e-5` é regularização numérica na escala normalizada. A cada passo, a função expected improvement (EI) escolhe o próximo candidato inédito maximizando a melhora esperada, em MW médios. Empate entre candidatos privilegia o menor ID depois do aquecimento.
- Todos os vencedores de validação são fixados antes de calcular qualquer MAE final. Cada vencedor é reajustado com todo o período anterior a 2026, e avaliado nos mesmos 304 dias de janeiro a outubro de 2026. A entrada de cada dia retém apenas observações anteriores. Não há reajuste entre dias do teste.
- 36 ajustes de boosting por busca mais um reajuste final, 360 + 10 no total. O processo gaussiano também tem custo, incluído no tempo de busca. Mesmo número de tentativas não significa mesmo custo: 75 e 300 iterações, por exemplo, podem levar tempos diferentes. Não se reaproveita ajuste entre métodos nem sementes, e a ordem dos métodos alterna para reduzir o efeito de ordem.
- O teste serve para reportar o desempenho de ambas as estratégias predefinidas, não para escolher a configuração ou semente que ficará em produção. As cinco sementes compartilham os mesmos períodos; mediana e faixa são descritivas, não intervalos de confiança nem evidência de superioridade universal.

## Saídas

- `metricas.json`: desenho, versões, vencedores, MAE em validação e teste, contagem de conquistas e diferenças pareadas.
- `tentativas.csv`: cada configuração na ordem observada, MAE, melhor MAE acumulada e EI quando aplicável; ID do candidato indexa o produto cartesiano na ordem da grade definida no código.
- `tempos.json`: duração de busca, incluindo GP/EI, sem reajuste final, sujeita ao computador e à carga.

## Resultado do ensaio de referência

MAE em MW médios, mediana e faixa mínimo–máximo das cinco buscas:

| Etapa | Aleatória | Bayesiana |
| --- | ---: | ---: |
| Validação temporal | 1.290,2 (1.245,8 a 1.331,9) | 1.245,8 (1.245,8 a 1.268,7) |
| Teste final | 1.232,4 (1.225,2 a 1.259,6) | 1.225,2 (1.183,5 a 1.225,2) |

No teste a referência semanal teve MAE 2.228,5. A busca bayesiana teve quatro vantagens e um empate nas cinco comparações pareadas, tanto na validação quanto no teste. A diferença pareada mediana (bayesiana menos aleatória) foi −21,5 na validação e −34,4 no teste. A mediana das diferenças não é a diferença das medianas. Em tempo de busca, as medianas foram 9,27 s na aleatória e 11,45 s na bayesiana, na primeira execução de referência. Isso é uma medição do ensaio completo de busca, não da sobrecarga isolada da função de aquisição, nem uma comparação sob orçamento de tempo.

## Gráficos

- [Processo gaussiano e melhora esperada](figuras/02-processo-gaussiano.png)
- [Curvas de validação](figuras/03-curvas.png)
- [Teste final por semente](figuras/04-teste.png)
