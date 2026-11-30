# 29 · Qualidade dos dados e monitoramento de ML em produção

Continuação didática do [capítulo de fraude tabular](../28-ml-classico-fraude/).
Não usa seus classificadores treinados: dois escores simples isolam a
qualidade do dado, a mudança de distribuição, a regressão de release e a
mudança da relação sinal–fraude. Somente dados sintéticos e biblioteca padrão
do Python. O laboratório não atua em produção.

```bash
cd capitulos/29-monitoramento-producao
python laboratorio.py --as-of 24 --saida dia24.json
python laboratorio.py --as-of 49 --saida dia49.json
python -m unittest discover -v
```

- Compare a coorte do dia 21 nos dois JSONs. No dia 24, a versão nova tem zero
  alertas contra 38,13% em sombra, mas os 121 rótulos de fraude ainda não tinham
  chegado. A precisão e o recall ficam indisponíveis.
- No dia 49, a v2 deixa passar 121 fraudes. Em replay sobre as mesmas linhas,
  v1 detecta 100, por custo ilustrativo total de R$12.330 em vez de R$30.250.
- Nos dias 28 e 35, v1 já está ativa e o recall cai para 5,69% apesar de o
  histograma de valor e a taxa de alerta não mudarem.
- A coorte do dia 14 teve 30 entradas encaminhadas à revisão: seu custo
  só cobre as 1.470 linhas que passaram no contrato. Não é economia comparável.

As coortes compartilham entradas de base para isolar cada cenário. Os
limiares e custos são parâmetros didáticos, não regras prontas para uso
operacional. As sugestões de rollback e retreino são apenas recomendações.
