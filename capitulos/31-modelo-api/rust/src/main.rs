use std::{env, error::Error, fmt, fs, sync::Arc};

use axum::{
    extract::{rejection::JsonRejection, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use serde::{de, Deserialize, Deserializer, Serialize};

const FEATURES: [&str; 7] = [
    "valor",
    "idade_conta_dias",
    "dispositivo_novo",
    "distancia_km",
    "tentativas_ultima_hora",
    "fora_do_horario",
    "muda_pais",
];
const N: usize = FEATURES.len();

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    schema_version: u32,
    model_version: String,
    preprocessing_version: String,
    decision_version: String,
    features: [String; N],
    mean: [f64; N],
    scale: [f64; N],
    coefficients: [f64; N],
    intercept: f64,
    threshold: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Features {
    valor: f64,
    idade_conta_dias: f64,
    dispositivo_novo: f64,
    distancia_km: f64,
    tentativas_ultima_hora: f64,
    fora_do_horario: f64,
    muda_pais: f64,
}

// Force JSON object parsing (Serde can otherwise accept positional arrays for structs)
// while retaining duplicate-key detection and strict field types.
struct Payload(Features);

impl<'de> Deserialize<'de> for Payload {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;
        impl<'de> de::Visitor<'de> for ObjectVisitor {
            type Value = Payload;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                write!(formatter, "um objeto JSON de atributos da transação")
            }

            fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Payload, A::Error> {
                Features::deserialize(de::value::MapAccessDeserializer::new(map)).map(Payload)
            }
        }
        d.deserialize_map(ObjectVisitor)
    }
}

impl Features {
    fn ordered(self) -> Result<[f64; N], &'static str> {
        let x = [
            self.valor,
            self.idade_conta_dias,
            self.dispositivo_novo,
            self.distancia_km,
            self.tentativas_ultima_hora,
            self.fora_do_horario,
            self.muda_pais,
        ];
        if x.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err("os atributos devem ser numéricos, finitos e não negativos");
        }
        if [x[2], x[5], x[6]].iter().any(|&v| v != 0.0 && v != 1.0) {
            return Err("indicadores devem ser 0 ou 1");
        }
        if self.tentativas_ultima_hora.fract() != 0.0 {
            return Err("tentativas_ultima_hora deve ter valor inteiro");
        }
        Ok(x)
    }
}

impl Model {
    fn parse(text: &str) -> Result<Self, Box<dyn Error>> {
        if !text.trim_start().starts_with('{') {
            return Err("artefato deve ser um objeto JSON".into());
        }
        let model: Self = serde_json::from_str(text)?;
        if model.schema_version != 1 {
            return Err("schema_version não suportada".into());
        }
        if !model.features.iter().map(String::as_str).eq(FEATURES) {
            return Err("atributos do artefato em ordem incorreta".into());
        }
        if [
            &model.model_version,
            &model.preprocessing_version,
            &model.decision_version,
        ]
        .iter()
        .any(|x| x.trim().is_empty())
        {
            return Err("identificador de versão vazio".into());
        }
        if model
            .mean
            .iter()
            .chain(&model.coefficients)
            .any(|x| !x.is_finite())
            || model.scale.iter().any(|&x| !x.is_finite() || x <= 0.0)
            || !model.intercept.is_finite()
        {
            return Err("parâmetros inválidos ou escala não positiva".into());
        }
        // The immediate successor of 1.0 represents the no-alert policy in Chapter 28.
        let no_alert = f64::from_bits(1.0_f64.to_bits() + 1);
        if !(0.0..=no_alert).contains(&model.threshold) {
            return Err("limiar inválido".into());
        }
        Ok(model)
    }

    fn score(&self, features: Features) -> Result<f64, &'static str> {
        // Match sklearn: apply StandardScaler before the product, intercept last.
        let x = features.ordered()?;
        let dot: f64 = x
            .iter()
            .enumerate()
            .map(|(i, &value)| ((value - self.mean[i]) / self.scale[i]) * self.coefficients[i])
            .sum();
        let logit = dot + self.intercept;
        if !logit.is_finite() {
            return Err("entrada fora do domínio numérico do modelo");
        }
        Ok(sigmoid(logit))
    }

    fn decision(&self, score: f64) -> &'static str {
        if score >= self.threshold {
            "review"
        } else {
            "allow"
        }
    }

    fn versions(&self) -> Versions {
        Versions {
            model_version: self.model_version.clone(),
            preprocessing_version: self.preprocessing_version.clone(),
            decision_version: self.decision_version.clone(),
        }
    }
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

#[derive(Serialize)]
struct Versions {
    model_version: String,
    preprocessing_version: String,
    decision_version: String,
}

#[derive(Serialize)]
struct Health {
    status: &'static str,
    #[serde(flatten)]
    versions: Versions,
}

#[derive(Serialize)]
struct Prediction {
    #[serde(flatten)]
    versions: Versions,
    score: f64,
    threshold: f64,
    decision: &'static str,
}

#[derive(Serialize)]
struct Invalid {
    detail: &'static str,
}

async fn health(State(model): State<Arc<Model>>) -> Json<Health> {
    Json(Health {
        status: "ok",
        versions: model.versions(),
    })
}

async fn predict(
    State(model): State<Arc<Model>>,
    payload: Result<Json<Payload>, JsonRejection>,
) -> Result<Json<Prediction>, (StatusCode, Json<Invalid>)> {
    let invalid = |detail| (StatusCode::UNPROCESSABLE_ENTITY, Json(Invalid { detail }));
    let Json(Payload(features)) = payload.map_err(|_| invalid("corpo JSON inválido"))?;
    let score = model.score(features).map_err(invalid)?;
    let prediction = Prediction {
        versions: model.versions(),
        score,
        threshold: model.threshold,
        decision: model.decision(score),
    };
    Ok(Json(prediction))
}

fn app(model: Model) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/predict/fraud", post(predict))
        .with_state(Arc::new(model))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let path = env::var("MODEL_PATH").unwrap_or_else(|_| "artifacts/fraud-v1.json".to_owned());
    let bind = env::var("API_BIND").unwrap_or_else(|_| "127.0.0.1:8001".to_owned());
    let model = Model::parse(&fs::read_to_string(&path)?)
        .map_err(|error| format!("artefato {path}: {error}"))?;
    let listener = tokio::net::TcpListener::bind(bind).await?;
    eprintln!(
        "Fraude {} em {}",
        model.model_version,
        listener.local_addr()?
    );
    axum::serve(listener, app(model)).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use axum::{
        body::{to_bytes, Body},
        http::{Request, Response},
    };
    use serde_json::{json, Value};
    use tower::ServiceExt;

    use super::*;

    fn artifact() -> Value {
        json!({
            "schema_version": 1, "model_version": "fraud-test",
            "preprocessing_version": "standard-test", "decision_version": "review-test",
            "features": FEATURES, "mean": [10., 0., 0., 0., 0., 0., 0.], "scale": ([2.; N]),
            "coefficients": [1., 0., 0., 0., 0., 0., 0.],
            "intercept": 0., "threshold": 0.5
        })
    }

    fn model() -> Model {
        Model::parse(&artifact().to_string()).unwrap()
    }

    fn example() -> Value {
        json!({
            "valor": 10, "idade_conta_dias": 0.5, "dispositivo_novo": 1.0,
            "distancia_km": 2.2, "tentativas_ultima_hora": 1.0, "fora_do_horario": 0,
            "muda_pais": 1
        })
    }

    async fn post_body(text: String, media: &str) -> Response<Body> {
        app(model())
            .oneshot(
                Request::post("/predict/fraud")
                    .header("content-type", media)
                    .body(Body::from(text))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn read_json(response: Response<Body>) -> Value {
        let bytes = to_bytes(response.into_body(), 16384).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[test]
    fn artifact_rejects_invalid_contract() {
        for (key, value) in [
            ("schema_version", json!(2)),
            ("model_version", json!(" ")),
            ("threshold", json!(1.001)),
            ("threshold", json!(-1.)),
            ("mean", json!(Vec::from([0.; N - 1]))),
            ("scale", json!(Vec::from([0.; N]))),
            ("features", json!(Vec::from([FEATURES[1]; N]))),
            ("unexpected", json!(true)),
        ] {
            let mut a = artifact();
            a[key] = value;
            assert!(
                Model::parse(&a.to_string()).is_err(),
                "accepts invalid {key}"
            );
        }
        assert!(Model::parse("[]").is_err());
    }

    #[test]
    fn threshold_inclusive_and_supports_no_alert_sentinel() {
        let mut m = model();
        assert_eq!(m.decision(0.5), "review");
        assert_eq!(m.decision(0.4999), "allow");
        let mut a = artifact();
        a["threshold"] = json!(f64::from_bits(1.0_f64.to_bits() + 1));
        m = Model::parse(&a.to_string()).unwrap();
        assert_eq!(m.decision(1.), "allow");
    }

    #[test]
    fn stable_sigmoid_tails() {
        assert_eq!(sigmoid(1000.), 1.);
        assert_eq!(sigmoid(-1000.), 0.);
    }

    #[tokio::test]
    async fn health_carries_active_versions() {
        let response = app(model())
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            read_json(response).await,
            json!({
                "status": "ok", "model_version": "fraud-test",
                "preprocessing_version": "standard-test", "decision_version": "review-test"
            })
        );
    }

    #[tokio::test]
    async fn predicts_score_and_decision() {
        let response = post_body(example().to_string(), "application/json").await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            read_json(response).await,
            json!({
                "model_version": "fraud-test", "preprocessing_version": "standard-test",
                "decision_version": "review-test", "score": 0.5, "threshold": 0.5, "decision": "review"
            })
        );
        let mut x = example();
        x["valor"] = json!(8.0);
        let predicted = read_json(post_body(x.to_string(), "application/json").await).await;
        let p = predicted["score"].as_f64().unwrap();
        assert!((p - 0.2689414213699951).abs() < 1e-15);
        assert_eq!(predicted["decision"], "allow");
    }

    #[tokio::test]
    async fn rejects_bad_schema_and_values() {
        for (key, value) in [
            ("dispositivo_novo", json!(0.8)),
            ("fora_do_horario", json!(2)),
            ("tentativas_ultima_hora", json!(1.1)),
            ("distancia_km", json!(-1.2)),
            ("idade_conta_dias", json!("2.0")),
            ("muda_pais", json!(true)),
            ("valor", json!(null)),
            ("unexpected", json!(7)),
        ] {
            let mut x = example();
            x[key] = value;
            assert_eq!(
                post_body(x.to_string(), "application/json").await.status(),
                StatusCode::UNPROCESSABLE_ENTITY,
                "{key}"
            );
        }
        let mut missing = example();
        missing.as_object_mut().unwrap().remove("valor");
        let overflow = example()
            .to_string()
            .replace("\"valor\":10", "\"valor\":1e999");
        let duplicate = example()
            .to_string()
            .replace("\"valor\":10", "\"valor\":10,\"valor\":11");
        for malformed in [
            missing.to_string(),
            "[10,0,0,0,0,0,0]".to_string(),
            "{".to_string(),
            overflow,
            duplicate,
        ] {
            assert_eq!(
                post_body(malformed, "application/json").await.status(),
                StatusCode::UNPROCESSABLE_ENTITY
            );
        }
        assert_eq!(
            post_body(example().to_string(), "text/plain")
                .await
                .status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
    }
}
