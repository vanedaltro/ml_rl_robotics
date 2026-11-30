"""Synthetic telecom retention lab: risk ranking, randomized pilot and policy value."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("months_active", "weekly_sessions", "tickets_30d", "late_payments_90d", "price_increase_pct")
MARGIN = 180.0
COST = 12.0
# Distinct customers in each cohort; campaign date is the first of the month.
# Skip June and September to allow at least 30 days for labels to mature.
TRAIN = (1, 2, 3, 4, 5)
VALIDATION = (7, 8)
TEST = (10, 11, 12)
PER_MONTH = 6000
CANDIDATES = (0.10, 0.20, 0.30, 0.40)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def cohort(month, seed=42):
    rng = np.random.default_rng([seed, month])
    n = PER_MONTH
    tenure = np.minimum(rng.integers(1, 73, n), 72)
    sessions = rng.poisson(4.8, n)
    tickets = rng.poisson(0.65, n)
    late = rng.binomial(3, 0.11, n)
    increase = rng.choice([0, 5, 10, 20], n, p=[0.67-month/100, 0.18, 0.11+month/100, 0.04])
    x = np.column_stack((tenure, sessions, tickets, late, increase))
    p0 = sigmoid(-1.73 - .023*tenure - .21*sessions + .43*tickets + .63*late + .088*increase + .023*(month-1))
    # Treatment changes churn only for a fraction of potential cancelers.
    # Price-sensitive customers respond more; repeated support failures respond less.
    response = np.where(increase >= 10, 0.60, 0.32) * np.where(tickets >= 3, 0.40, 1)
    p1 = p0 * (1 - response)
    offer = rng.integers(0, 2, n).astype(bool) if month not in TRAIN else np.zeros(n, dtype=bool)
    y = (rng.random(n) < np.where(offer, p1, p0)).astype(int)
    return x, y, offer, p0, p1

def assemble(months, seed):
    return tuple(np.concatenate(v) for v in zip(*(cohort(m, seed) for m in months)))

def randomized_net(y, treatment, mask):
    """ITT value relative to contacting nobody, with 50% experimental propensity."""
    contribution = 2 * np.where(treatment, -y, y) * MARGIN - COST
    return float(np.sum(contribution[mask]))

def expected_value(delta, mask, margin=MARGIN, cost=COST):
    n = int(mask.sum())
    prevented = float(np.sum(delta[mask]))
    gross = margin * prevented
    spend = cost * n
    return {"ofertas": n, "evitados_esperados": prevented, "margem_preservada": gross,
            "custo_total": spend, "economia_liquida": gross-spend,
            "roi": (gross-spend)/spend if spend else None,
            "custo_equilibrio_por_oferta": gross/n if n else None}

def experiment(seed=42):
    x, y, _, _, _ = assemble(TRAIN, seed)
    xv, yv, tv, _, _ = assemble(VALIDATION, seed)
    xt, yt, tt, p0, p1 = assemble(TEST, seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(x,y)
    score = model.predict_proba(xv)[:,1]
    validation = [{"fracao_nominal": 0.0, "limiar": None, "economia_itt_estimada": 0.0}]
    for q in CANDIDATES:
        cutoff = float(np.quantile(score, 1-q))
        validation.append({"fracao_nominal": q, "limiar": cutoff,
                           "economia_itt_estimada": randomized_net(yv, tv, score >= cutoff)})
    chosen = max(validation, key=lambda v: v["economia_itt_estimada"])
    scores = model.predict_proba(xt)[:,1]
    cutoff = chosen["limiar"]
    mask = scores >= cutoff if cutoff is not None else np.zeros(len(xt), dtype=bool)
    delta = p0-p1
    none = expected_value(delta, np.zeros(len(xt), dtype=bool))
    all_ = expected_value(delta, np.ones(len(xt), dtype=bool))
    targeted = expected_value(delta, mask)
    # Uniform sample without replacement of n customers: E(sum(delta)) = n*mean(delta).
    random = expected_value(np.full_like(delta, delta.mean()), mask)
    controls = ~tt
    return {
        "seed": seed, "dias_horizonte": 30,
        "meses": {"treino": TRAIN, "validacao": VALIDATION, "teste": TEST},
        "n": {"treino": len(x), "validacao": len(xv), "teste": len(xt), "controles_teste": int(controls.sum())},
        "churn_controles_teste": float(yt[controls].mean()),
        "roc_auc_teste_controles": float(roc_auc_score(yt[controls],scores[controls])),
        "average_precision_teste_controles": float(average_precision_score(yt[controls],scores[controls])),
        "brier_teste_controles": float(brier_score_loss(yt[controls],scores[controls])),
        "premissas_simuladas": {"margem_por_cancelamento_evitado": MARGIN, "custo_por_oferta": COST},
        "validacao_aleatorizada": validation,
        "escolha": chosen,
        "politicas_teste": {"nenhuma": none, "todas": all_, "aleatoria_mesma_verba": random, "segmentada": targeted},
        "segmentada_estimativa_itt_teste": randomized_net(yt,tt,mask),
        "sensibilidade_segmentada": [
            {"margem": m, "custo": c, "multiplicador_efeito": f,
             "economia_liquida": expected_value(delta*f,mask,m,c)["economia_liquida"]}
            for m,c,f in ((100,12,1),(180,8,1),(180,16,1),(180,12,.5),(180,12,0))
        ],
        "artefato_logistico": {
            "features": FEATURES, "mean": model[0].mean_.tolist(), "scale": model[0].scale_.tolist(),
            "weights": model[1].coef_[0].tolist(), "intercept": float(model[1].intercept_[0]),
            "campaign_threshold": cutoff,
        },
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(experiment(args.seed), indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    else:
        print(text)

if __name__ == "__main__":
    main()
