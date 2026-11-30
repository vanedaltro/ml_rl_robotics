# Churn de telecom: quais descontos compensam?

Uma operadora fictícia quer antecipar cancelamentos nos próximos 30 dias. Em vez de dar desconto a toda a base, o CRM pode usar o risco estimado para definir um público e usar um experimento para descobrir se a oferta muda o resultado. Em streaming, a mesma pergunta usa sinais anteriores à decisão, como queda nas sessões e chamados de suporte. Uma campanha deve respeitar consentimento, regras de elegibilidade e limites de contato. Nunca use eventos posteriores ao disparo como entradas.

## Rodar em CPU

```sh
python -m pip install -r requirements.txt
python churn.py --output resultados-cpu.json
python -m unittest -v test_churn
```

O laboratório recebe uma semente opcional (`--seed`). Não usa clientes reais, nem manda contatos. O JSON contém os parâmetros da logística e do scaler. O valor do limiar representa somente a política e as premissas deste experimento.

## Protocolo

- Cada cliente sintético entra uma vez, no primeiro dia do seu mês. Features disponíveis antes da decisão: meses ativo, sessões semanais, chamados nos últimos 30 dias, atrasos nas últimas três faturas, reajuste percentual conhecido. O rótulo é cancelar nos 30 dias seguintes. Não há identificador de cliente na entrada.
- Janeiro–maio: 30.000 clientes sem oferta. `StandardScaler` e regressão logística aprendem só com estes dados. Julho–agosto: piloto aleatório de 12.000 clientes, 50% de chance de receber a oferta por cliente. Junho e setembro vazios permitem a maturação dos rótulos antes da etapa seguinte.
- Na validação, comparamos nenhum contato e limites que segmentariam 10%, 20%, 30% e 40% da população de validação. Para cada candidato, estimamos churn evitado por intenção de tratar, ponderando o grupo controle com +2 e o grupo oferta com −2, pois ambas as probabilidades de atribuição são 1/2. Subtraímos o custo por oferta que seria disparada pela política. Congelamos o limite vencedor antes de outubro–dezembro.
- No teste, os 9.103 controles avaliam a previsão de risco sem oferta, separadamente da política. Medimos ROC-AUC, AP e Brier. Para o valor econômico esperado na simulação, usamos os dois riscos conhecidos pelo simulador, sem expô-los ao modelo ou seleção. O teste também contém dados aleatorizados, permitindo uma estimativa ITT ruidosa independente.

## Economia incremental

Se `p0` é o risco de cancelar sem oferta, `p1` o risco com oferta, `M` a margem de contribuição preservada por retenção incremental e `C` o custo marginal esperado por oferta elegível, então:

```
cancelamentos evitados = soma sobre os selecionados de (p0 - p1)
economia líquida = M * cancelamentos evitados - C * ofertas
```

Fixamos M=R$180 e C=R$12 (custo esperado incluindo o desconto e contato, inclusive quando seria oferecido a quem já ficaria). Não tratamos faturamento bruto, clientes de alto risco ou descontos resgatados como retenções causais. As pessoas reagem de forma diferente no simulador: reajuste alto aumenta a resposta, mas chamados repetidos a reduzem. Na prática, substitua o custo fixo pelo custo incremental medido do contato, dos descontos efetivamente pagos e de outros efeitos no ticket/margem, sem contagem dupla. Horizonte da margem e custo precisa ser consistente com a campanha.

| Política no teste | Ofertas | Cancelamentos evitados esperados | Economia líquida esperada |
|---|---:|---:|---:|
| Nenhuma | 0 | 0 | R$ 0 |
| Todas | 18.000 | 765,13 | −R$ 78.277,48 |
| Aleatória, mesma verba | 3.762 | 159,91 | −R$ 16.359,99 |
| Segmentada, limiar congelado | 3.762 | 417,23 | R$ 29.957,31 |

O limiar 0,126897 escolheu 20% na validação e 20,9% no teste: um limiar fixo não garante quota. A comparação aleatória é a expectativa exata entre amostras uniformes de mesmo tamanho, não uma amostra conveniente. A segmentada investiu R$45.144, preservou R$75.101,31 de margem bruta incremental e teve 66,36% de ROI esperado; ponto de equilíbrio R$19,96 por oferta (efeito médio mínimo de 6,67 pontos percentuais ao custo atual). Se o efeito real fosse metade do simulado, a economia viraria prejuízo de R$7.593,35. O AP foi 0,2973 ante prevalência de 0,1047 nos controles, AUC 0,7444 e Brier 0,0849. O ITT aleatório no teste estimou R$47.736, uma realização ruidosa que não substitui a expectativa do simulador. Não houve ganho observado numa empresa real.

## Antes de operar

Congele a elegibilidade, estratifique por risco quando fizer sentido e distribua oferta e controle aleatoriamente entre os elegíveis. Se mudar a política, guarde um grupo controle; para achar quem responde melhor, tenha sobreposição entre tratamento e controle em todos os segmentos que pretende comparar. Registre atribuição, entrega, resgate e cancelamento com as datas. Analise por atribuição, incluindo quem não abriu ou não aceitou a oferta. Defina horizonte, métricas, tamanho amostral e regra de parada de antemão; reporte incerteza, custo, margem incremental e efeitos por segmento. Observe cancelamentos apenas quando a janela estiver madura; depois verifique se houve retenção ou simples adiamento do churn. Só implemente um modelo de uplift com dados adequados para estimar a diferença entre oferta e ausência de oferta; risco sozinho não identifica esse efeito.
