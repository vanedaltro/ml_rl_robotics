"""Contrato independente de scikit-learn: escala, score e decisão de revisão."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

FEATURES = ("valor", "idade_conta_dias", "dispositivo_novo", "distancia_km",
            "tentativas_ultima_hora", "fora_do_horario", "muda_pais")
FLAGS = ("dispositivo_novo", "fora_do_horario", "muda_pais")
VERSIONS = ("model_version", "preprocessing_version", "decision_version")
ROOT = Path(__file__).resolve().parent


def number(value):
    if type(value) not in (int, float):
        raise ValueError("esperado número JSON")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("número fora da faixa") from exc
    if not math.isfinite(value):
        raise ValueError("esperado número finito")
    return value


@dataclass(frozen=True)
class Model:
    versions: tuple
    mean: tuple
    scale: tuple
    coefficients: tuple
    intercept: float
    threshold: float

    @classmethod
    def load(cls, path):
        a = json.loads(Path(path).read_text(encoding="utf-8"))
        if type(a["schema_version"]) is not int or a["schema_version"] != 1 or tuple(a["features"]) != FEATURES:
            raise ValueError("schema ou colunas incompatíveis")
        versions = tuple(a[k] for k in VERSIONS)
        if any(not isinstance(v, str) or not v.strip() for v in versions):
            raise ValueError("versões ausentes")
        mean, scale, coef = (tuple(map(number, a[k])) for k in ("mean", "scale", "coefficients"))
        th = number(a["threshold"])
        if not (len(mean) == len(scale) == len(coef) == len(FEATURES)
                and all(s > 0 for s in scale) and 0 <= th <= math.nextafter(1., math.inf)):
            raise ValueError("dimensões, escala ou limiar inválidos")
        return cls(versions, mean, scale, coef, number(a["intercept"]), th)

    @property
    def ids(self):
        return dict(zip(VERSIONS, self.versions, strict=True))

    def predict(self, payload):
        if type(payload) is not dict or payload.keys() != set(FEATURES):
            raise ValueError("campos inesperados ou ausentes")
        vals = {k: number(payload[k]) for k in FEATURES}
        if min(vals.values()) < 0 or any(vals[k] not in (0, 1) for k in FLAGS) or not vals["tentativas_ultima_hora"].is_integer():
            raise ValueError("valor fora do domínio")
        logit = self.intercept
        for k, m, s, w in zip(FEATURES, self.mean, self.scale, self.coefficients, strict=True):
            logit += w * ((vals[k] - m) / s)
        if not math.isfinite(logit):
            raise ValueError("score não finito")
        e = math.exp(-abs(logit))
        score = 1 / (1 + e) if logit >= 0 else e / (1 + e)
        return {**self.ids, "score": score, "threshold": self.threshold,
                "decision": "review" if score >= self.threshold else "allow"}
