# Churn com A/B: risco versus uplift

Dois assinantes correm o mesmo risco de cancelar. Um recebeu reajuste e reconsideraria com desconto. Outro abriu vários chamados porque o serviço falhou: desconto não conserta a conexão. O modelo de risco ordena pela primeira pergunta, a chance de cancelar sem oferta. Uplift estima a redução nessa chance causada por receber a oferta.

## Reproduzir em CPU

```sh
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python uplift.py --output resultados-cpu.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest -v test_uplift
```

Opcional: use `--seed 9` e grave em outro arquivo. O JSON versionado usa semente 42. Não precisa de GPU, rede ou dados de clientes.

## O que é aleatorizado

Cada inscrito sintético aparece em apenas um mês e tem apenas informações disponíveis antes da oferta: tempo como cliente, horas semanais, chamados em 30 dias, atrasos em 90 dias e reajuste conhecido. Churn = cancelamento nos 30 dias seguintes. Atribuição de oferta independente, com probabilidade 0,5. No simulador, descontos respondem melhor ao reajuste, menos a falhas de atendimento, e podem até aumentar levemente o churn em alguns perfis. São premissas didáticas, não descobertas sobre clientes reais.

- Treino: janeiro a maio, 40 mil. Um classificador por braço (T-learner) aprende p0 = P(cancelar sem oferta | X) e p1 = P(cancelar com oferta | X).
- Validação: julho e agosto, 16 mil. Seleciona profundidade pela menor perda de Brier no braço observado, sem consultar os riscos verdadeiros do simulador. Junho e setembro vazios dão tempo para rotular.
- Teste: outubro a dezembro, 24 mil do A/B. Os modelos congelados pontuam as features. As listas usam 20% exatos na avaliação por lote (empates pela ordem estável das linhas), sem consultar oferta atribuída ou desfecho. Na prática, use uma chave estável para desempate e defina a janela em que a quota vale.
- Risco classifica por p0; uplift, por p0 − p1. Mesmo orçamento. A política nenhuma mede o zero incremental. Uma lista com quota obrigatória pode selecionar clientes de valor previsto negativo; para quota como teto, avalie selecionar apenas quem também ultrapassa o custo de equilíbrio.

## Como estimar cancelamentos evitados sem ver os dois mundos

Para o indivíduo, não vemos ao mesmo tempo o que aconteceria com e sem oferta. No A/B, a aleatorização garante comparação populacional. Usamos a propensão conhecida e um desfecho construído a partir das previsões e seus resíduos:

```python
phi = mu0 - mu1 + (1-t)*(y-mu0)/(1-e) - t*(y-mu1)/e
net_per_customer = selected*(180*phi - 12)
```

Aqui, t vale 1 para quem foi atribuído à oferta e 0 para controle; y indica cancelamento; e=0,5; mu0 e mu1 são previsões congeladas. Este é um estimador AIPW: dado X, os resíduos ponderados corrigem erro médio nos modelos com a propensão verdadeira. Valor positivo significa cancelamentos evitados. Soma-se o valor (não necessariamente inteiro) do grupo selecionado. Como duas políticas atuam sobre os mesmos inscritos, tome a diferença por pessoa antes de calcular o intervalo. Os IC95% normais aproximados usam os pseudoresultados do teste com políticas e modelos tratados como fixos: não incluem instabilidade de treino, escolha sucessiva de políticas, flutuação da quota em novos lotes ou mudança de população.

## Resultado do cenário

| Política | Ofertas | Retenções estimadas (AIPW) | Margem líquida estimada |
|---|---:|---:|---:|
| Nenhuma | 0 | 0 | R$ 0 |
| Risco | 4.800 | 292,44 | −R$ 4.961,18 |
| Uplift | 4.800 | 621,10 | R$ 54.197,51 |

Diferença pareada: R$ 59.158,69 (IC95% aproximado: R$ 36.409,29 a R$ 81.908,09). As listas compartilham 1.633 clientes; 20,50% de interseção sobre a união. A margem de contribuição preservada é R$180 por retenção incremental, e cada oferta custa R$12 em expectativa, incluindo contato e descontos concedidos a clientes que já permaneceriam. É o valor sobre **nenhuma oferta**, não faturamento, nem economia garantida. O simulador (não disponível em campo) permite calcular a diferença esperada usando p0 e p1 verdadeiros apenas como diagnóstico, após congelar as listas; o risco isolado não está comprovadamente no prejuízo (seu intervalo cobre zero e a expectativa do simulador é R$510,39).

## Do laboratório ao CRM

Defina elegibilidade e consentimento; escolha unidade de aleatorização (conta ou domicílio se houver interferência) e bloqueie por segmentos relevantes. Defina orçamento, custos e horizonte; dimensione amostra e registre a atribuição separada de aceite/resgate. Analise por intenção de tratar para estimar o valor de oferecer, não só o efeito entre quem aceitou. Preserve braços de comparação e sobreposição, acompanhe margem, cancelamento e eventual adiamento do churn; monitore disparidades de contato e custo por segmento. Se ofertas têm efeitos indiretos, custos variáveis ou competição entre assinantes, este estimador simplificado precisa de adaptação. A saída deste exemplo não envia descontos.
