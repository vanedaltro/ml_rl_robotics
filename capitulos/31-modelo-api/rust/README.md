# API de fraude com Axum

A API recebe o mesmo artefato JSON que o serviço Python: sete atributos em ordem fixa,
média, escala, coeficientes, intercepto, limiar e versões independentes para modelo,
pré-processamento e decisão. Axum extrai o corpo JSON, Tokio atende HTTP e Rust calcula
o mesmo modelo logístico, em `f64`. Não há cópia dos parâmetros em Rust nem retreino
dentro do servidor.

A partir da raiz do laboratório, com o artefato exportado pelo código Python:

```sh
cargo test --locked --manifest-path rust/Cargo.toml
cargo build --release --locked --manifest-path rust/Cargo.toml
MODEL_PATH=artifacts/fraud-v1.json API_BIND=127.0.0.1:8001 rust/target/release/fraud-api
```

```sh
curl -s http://127.0.0.1:8001/health
curl -s http://127.0.0.1:8001/predict/fraud \
  -H 'Content-Type: application/json' \
  -d '{"valor":250,"idade_conta_dias":14,"dispositivo_novo":1,"distancia_km":80,"tentativas_ultima_hora":4,"fora_do_horario":1,"muda_pais":0}'
```

A resposta de previsão contém `score`, `threshold`, `decision` e as três versões.
`review` representa revisão humana quando o score é maior ou igual ao limiar; `allow`
representa não abrir alerta no exemplo, sem movimentação real. O contrato rejeita
atributos ausentes, extras, repetidos, não numéricos, negativos ou fora da faixa
dos indicadores binários. Tentativas exigem valor inteiro. Um artefato inválido
interrompe a inicialização. A versão muda por reinício com outro artefato, não por
mutação em tempo de requisição. O limite de corpo padrão do extrator Json de Axum é 2 MiB.

Latência de loopback com compilação `--release` é apenas uma medida local do serviço
de demonstração, sem TLS, gateway, autenticação nem chamadas a banco de dados.
