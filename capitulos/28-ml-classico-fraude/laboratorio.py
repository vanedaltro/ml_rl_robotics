"""Fraude tabular sintética: treine, escolha o limiar e só depois avalie."""
import argparse
import json
from pathlib import Path

import numpy as np
import sklearn
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

COLUNAS = [
    "valor", "idade_conta_dias", "dispositivo_novo", "distancia_km",
    "tentativas_ultima_hora", "fora_do_horario", "muda_pais",
]
MODELO_INGENUO = "Nenhum alerta"


def gerar_dados(n=20000, semente=2026):
    """Todos os atributos podem existir no instante da transação fictícia."""
    rng = np.random.default_rng(semente)
    valor = rng.lognormal(4.5, 0.85, n)
    idade = rng.lognormal(4.9, 1.14, n)
    dispositivo = rng.binomial(1, 0.16, n)
    distancia = rng.lognormal(3.0, 1.38, n)
    tentativas = rng.poisson(1.2, n)
    horario = rng.binomial(1, 0.19, n)
    pais = rng.binomial(1, 0.06, n)
    # Rótulos probabilísticos, sem expor a fórmula nem o ruído ao classificador.
    logit = (
        -4.55 + 0.38 * np.log(valor / 90) - 0.16 * np.log(idade / 135)
        + 0.70 * dispositivo + 0.13 * tentativas + 0.25 * horario
        + 0.45 * pais + 1.40 * (dispositivo * (distancia > 125))
        + 1.85 * ((tentativas >= 3) & (idade < 35))
        + 2.10 * ((valor > 250) & (distancia > 120))
        + rng.normal(0, 0.65, n)
    )
    x = np.column_stack((valor, idade, dispositivo, distancia, tentativas, horario, pais))
    y = rng.binomial(1, expit(logit))
    return x, y


def particoes(y, semente):
    """Índices 60/20/20, sem sobreposição, estratificados pelo rótulo."""
    treino, restante = train_test_split(
        np.arange(y.size), test_size=0.4, stratify=y, random_state=semente,
    )
    validacao, teste = train_test_split(
        restante, test_size=0.5, stratify=y[restante], random_state=semente + 1,
    )
    return treino, validacao, teste


def escolher_limiar(y, scores, custo_fp, custo_fn):
    """Examina todos os grupos de scores distintos na validação, não empates parciais."""
    scores = np.asarray(scores, dtype=float)
    ordem = np.argsort(-scores, kind="stable")
    s = scores[ordem]
    ys = y[ordem]
    extremos = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    vp = np.r_[0, np.cumsum(ys)[extremos]]
    fp = np.r_[0, extremos + 1] - vp
    custo = custo_fp * fp + custo_fn * (int(y.sum()) - vp)
    i = np.argmin(custo)  # empates: menos alertas
    limiares = np.r_[np.nextafter(1., np.inf), s[extremos]]
    return float(limiares[i])


def metricas(y, scores, limiar, custo_fp, custo_fn):
    alerta = np.asarray(scores, dtype=float) >= limiar
    p = y == 1
    vp = int(np.count_nonzero(alerta & p))
    fp = int(np.count_nonzero(alerta & ~p))
    fn = int(np.count_nonzero(~alerta & p))
    vn = int(np.count_nonzero(~alerta & ~p))
    return {
        "limiar": float(limiar), "vp": vp, "fp": fp, "fn": fn, "vn": vn,
        "alertas": vp + fp, "precisao": vp / (vp + fp) if vp + fp else None,
        "recall": vp / (vp + fn) if vp + fn else None,
        "acuracia": (vp + vn) / len(y), "custo_fp": custo_fp * fp,
        "custo_fn": custo_fn * fn, "custo_total": custo_fp * fp + custo_fn * fn,
    }


def modelos(semente):
    return {
        "Regressão logística": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=300, random_state=semente)
        ),
        "Boosting": HistGradientBoostingClassifier(
            max_iter=140, learning_rate=.075, max_leaf_nodes=15,
            l2_regularization=2., early_stopping=False, random_state=semente,
        ),
        "MLP": make_pipeline(
            StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(24, 12), alpha=.02, max_iter=320,
                early_stopping=False, n_iter_no_change=15, random_state=semente,
            ),
        ),
    }


def experimento(n=20000, semente=2026, custo_fp=15., custo_fn=250.):
    x, y = gerar_dados(n, semente)
    treino, validacao, teste = particoes(y, semente)
    resultados = {}
    # O mesmo conjunto de colunas e exemplos alimenta os três estimadores.
    with threadpool_limits(limits=1):
        for nome, modelo in modelos(semente).items():
            modelo.fit(x[treino], y[treino])
            probs_val = modelo.predict_proba(x[validacao])[:, 1]
            limiar = escolher_limiar(y[validacao], probs_val, custo_fp, custo_fn)
            probs_teste = modelo.predict_proba(x[teste])[:, 1]
            precisao, recall, _ = precision_recall_curve(y[teste], probs_teste)
            resultados[nome] = {
                "ap_teste": float(average_precision_score(y[teste], probs_teste)),

                "validacao_escolhido": metricas(y[validacao], probs_val, limiar, custo_fp, custo_fn),
                "teste_limiar_05": metricas(y[teste], probs_teste, .5, custo_fp, custo_fn),
                "teste_escolhido": metricas(y[teste], probs_teste, limiar, custo_fp, custo_fn),
                "curva_pr_teste": list(zip(recall[::8].tolist() + [float(recall[-1])],
                                           precisao[::8].tolist() + [float(precisao[-1])])),
            }
    split = {
        k: {"transacoes": len(v), "fraudes": int(y[v].sum()), "taxa": float(y[v].mean())}
        for k, v in (("treino", treino), ("validacao", validacao), ("teste", teste))
    }
    return {
        "semente": semente, "sklearn": sklearn.__version__, "numpy": np.__version__,
        "colunas": COLUNAS, "amostras": n, "divisao": split,
        "pesos_exemplo": {"fp": custo_fp, "fn": custo_fn, "moeda": "BRL ilustrativo"},
        "teste_nenhum_alerta": metricas(y[teste], np.zeros(len(teste)),
                                         .5, custo_fp, custo_fn),
        "modelos": resultados,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--semente", type=int, default=2026)
    parser.add_argument("--custo-fp", type=float, default=15.)
    parser.add_argument("--custo-fn", type=float, default=250.)
    parser.add_argument("--saida", type=Path)
    args = parser.parse_args()
    if args.n < 2000 or min(args.custo_fp, args.custo_fn) <= 0 or not np.isfinite([args.custo_fp, args.custo_fn]).all():
        parser.error("use pelo menos 2.000 transações e custos finitos positivos.")
    resultado = experimento(args.n, args.semente, args.custo_fp, args.custo_fn)
    saida = json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False)
    if args.saida:
        args.saida.write_text(saida + "\n", encoding="utf-8")
    else:
        print(saida)


if __name__ == "__main__":
    main()
