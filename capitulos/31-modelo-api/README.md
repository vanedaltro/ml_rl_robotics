# Capítulo 31. Do modelo treinado à API: antifraude e churn

Este laboratório serve a regressão logística do capítulo 28 em **FastAPI** e **Axum** usando o mesmo artefato JSON. Um segundo laboratório estima risco de cancelamento em telecom e simula a economia incremental de uma campanha de retenção. Tudo usa dados sintéticos; nenhuma chamada a clientes, contas ou sistemas de pagamentos.

## Treinar e iniciar
Recomendado: Python 3.12 e Rust estável compatível com o lockfile. Execute a partir da pasta deste capítulo:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lab.txt
python treinar.py
python -m unittest -v test_api
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Em outro terminal, a partir da mesma pasta:

```bash
cargo test --manifest-path rust/Cargo.toml --locked
cargo run --release --locked --manifest-path rust/Cargo.toml
```

O Python lê `MODEL_PATH` (padrão: `artifacts/fraud-v1.json`). O Rust usa o mesmo caminho relativo por padrão e aceita `API_BIND` (padrão: `127.0.0.1:8001`). As duas APIs retornam as versões de modelo, pré-processamento e decisão em `GET /health` e `POST /predict/fraud`. A API Python oferece OpenAPI interativo em `/docs`; não há Swagger embutido neste Axum.

```bash
curl -fsS http://127.0.0.1:8000/predict/fraud \
  -H 'Content-Type: application/json' \
  -d '{"valor":250,"idade_conta_dias":12,"dispositivo_novo":1,"distancia_km":180,"tentativas_ultima_hora":4,"fora_do_horario":1,"muda_pais":0}'

python verificar_http.py --rodadas 4 --n 1500
python churn/churn.py --output churn/resultados-cpu.json
python gerar_figuras.py
```

## O que fica congelado
- `model_version`: coeficientes e intercepto. `preprocessing_version`: contrato de colunas, média e escala do treino. `decision_version`: política de limiar, escolhida na validação com custo falso positivo R$ 15 e falso negativo R$ 250.
- `schema_version`: formato do arquivo, separado dos três identificadores. A ordem dos campos no JSON de entrada não importa; a ordem das colunas no artefato importa.
- `review` quando `score >= threshold`, sem arredondar. `allow` significa “não abriu alerta segundo esta regra” e não autoriza pagamento real.
- `treinar.py` gera `artifacts/referencia-teste.json` (4.000 previsões de referência do scikit-learn, sem rótulos). `verificar_http.py` compara todo o teste em portas reais, verifica códigos de erro e mede p50/p95/p99 no mesmo cliente com keep-alive. Referência gerável; não é necessário versionar o arquivo grande.
- As versões são identificadores de release, não assinaturas. Em produção, fixe também digest, esquema de features, dependências, autorização, limites, proteção de logs e artefatos vindos de origem confiável.

## Churn
O serviço HTTP deste capítulo tem foco no antifraude. O churn é um laboratório independente de modelagem e decisão de campanha, em `churn/`, com exportação dos números da logística. O custo é por oferta enviada (inclui custo médio imputado ao desconto); o valor é margem, não faturamento. O retorno simulado não é promessa: valide efeito incremental com um grupo de controle sorteado, restrições de negócio e margem líquida medida.

Teste do segundo laboratório: `(cd churn && python -m unittest -v test_churn)`. A fonte `fonte/ch28.py` é uma cópia do laboratório original do capítulo 28, incluída para reproduzir o export mesmo fora do repositório.
