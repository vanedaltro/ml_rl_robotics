# Capítulo 28 · ML clássico para fraude sintética

Compare regressão logística, árvores com gradient boosting e uma MLP nas mesmas transações. O objetivo é separar o ranking do modelo da decisão de gerar um alerta.

![Protocolo: treino, validação e teste](figuras/02-protocolo.png)

## Reproduza em CPU

Recomendado: Python 3.12. Os dados são gerados na hora; não há arquivos de clientes nem datasets para baixar. A instalação das bibliotecas precisa de rede.

```bash
cd capitulos/28-ml-classico-fraude
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python laboratorio.py --saida meu-resultado.json
python -m unittest -v
```

No PowerShell, ative com `.venv\Scripts\Activate.ps1`.

Para experimentar custos e sementes diferentes:
```bash
python laboratorio.py --semente 37 --custo-fp 25 --custo-fn 250 --saida cenario.json
```

Para regenerar as ilustrações:
```bash
python -m pip install matplotlib
python gerar_figuras.py --dados resultados-cpu.json
```

## O que o resultado mede

- 20 mil transações sintéticas (12 mil treino, 4 mil validação, 4 mil teste). No teste, 100 fraudes: prevalência de 2,5%.
- Limiar escolhido na validação para cada modelo, com custo ilustrativo de R$ 15 por falso positivo e R$ 250 por falso negativo.
- O teste compara nenhum alerta, limiar 0,50 e limiar escolhido. Inclui AP, precisão, recall, volume de alertas, matriz de confusão e custos separados.
- A logística teve maior recall (22%), mas 300 falsos alertas. O boosting teve custo de R$ 23.325; o MLP ficou a apenas R$ 25, contra R$ 25.000 sem alertas. Uma única semente não define um vencedor.

![Resultados medidos no teste](figuras/03-resultados.png)

Consulte [resultados-cpu.json](resultados-cpu.json) para limiares sem arredondamento, AP e as curvas precisão–recall (amostradas para visualização). Precisão é `null` quando não há alertas. Os valores em reais são exemplos didáticos, não perdas medidas. O teste não modela mudança temporal, fila de revisão ou cenários reais de autorização.

**Validação:** sete testes aprovados em Linux CPU (Python 3.12.14, scikit-learn 1.8.0). O CLI regenerou o JSON de referência byte por byte no ambiente de validação.
