"""Regenera artefato e previsões de referência com a logística original do cap. 28."""
import json
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from fonte import ch28
from modelo import FEATURES, ROOT


def dump(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def exportar(pasta):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    x, y = ch28.gerar_dados()
    train, val, test = ch28.particoes(y, 2026)
    pipe = ch28.modelos(2026)["Regressão logística"]
    with threadpool_limits(limits=1):
        pipe.fit(x[train], y[train])
        threshold = ch28.escolher_limiar(y[val], pipe.predict_proba(x[val])[:, 1], 15, 250)
        reference = pipe.predict_proba(x[test])[:, 1]
    scaler, clf = [step for _, step in pipe.steps]
    artifact = dict(schema_version=1, model_version="fraud-logreg-v1",
                    preprocessing_version="fraud-standard-scaler-v1", decision_version="fraud-review-cost-v1",
                    features=list(FEATURES), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                    coefficients=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]),
                    threshold=threshold)
    dump(pasta / "fraud-v1.json", artifact)
    cases = [
        {"input": dict(zip(FEATURES, features, strict=True)), "score": float(p),
         "decision": "review" if p >= threshold else "allow"}
        for features, p in zip(x[test].tolist(), reference, strict=True)
    ]
    dump(pasta / "referencia-teste.json", cases)
    dump(pasta / "metadados-treino.json",
         {"numpy": np.__version__, "scikit_learn": sklearn.__version__, "seed": 2026,
          "sizes": [len(train), len(val), len(test)], "threshold": threshold,
          "test": ch28.metricas(y[test], reference, threshold, 15, 250)})
    return pipe


if __name__ == "__main__":
    exportar(ROOT / "artifacts")
