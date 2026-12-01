"""Simulação de churn: compare risco e efeito causal com o mesmo orçamento."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = ("meses_cliente", "horas_semanais", "chamados_30d", "atrasos_90d", "reajuste_pct")
TRAIN, VALIDATION, TEST = (1, 2, 3, 4, 5), (7, 8), (10, 11, 12)
PER_MONTH = 8000
E, MARGIN, COST, FRACTION = .5, 180.0, 12.0, .20

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def simulate(months, seed):
    data = []
    for m in months:
        rng = np.random.default_rng([seed, m])
        n = PER_MONTH
        months_active = rng.integers(1, 49, n)
        hours = rng.poisson(5, n)
        tickets = rng.poisson(.85, n)
        late = rng.binomial(3, .12, n)
        raise_pct = rng.choice([0, 5, 10, 20], n, p=[.57-m*.007, .20, .18+m*.007, .05])
        x = np.column_stack([months_active, hours, tickets, late, raise_pct])
        p0 = sigmoid(-1.45 - .018*months_active - .15*hours + .65*tickets +
                     .26*late + .034*raise_pct + .02*m)
        # Under these artificial assumptions, a discount often saves someone
        # facing a price increase but rarely resolves recurring service failures.
        lift = np.where((raise_pct >= 10) & (tickets <= 1), .70*p0,
                        np.where((raise_pct >= 10) & (tickets == 2), .24*p0,
                                 np.where(tickets >= 3, -.025*(1-p0), .12*p0)))
        p1 = p0-lift
        t = (rng.random(n) < E).astype(int)
        y = (rng.random(n) < np.where(t, p1, p0)).astype(int)
        data.append((x,t,y,p0,p1))
    return tuple(np.concatenate(cols) for cols in zip(*data))

def select(scores, size):
    if not 0 <= size <= len(scores):
        raise ValueError("quota fora do intervalo")
    ids = np.arange(len(scores))
    selected = np.zeros(len(scores), dtype=bool)
    selected[np.lexsort((ids, -scores))[:size]] = True
    return selected

def fit(train, validation, seed):
    x,t,y = train
    vx,vt,vy = validation
    candidates = []
    # Common depth picked by outcome prediction, not holdout effect or profit.
    for depth in (2, 3, 5):
        models = [HistGradientBoostingClassifier(max_depth=depth, max_iter=100,
                    min_samples_leaf=100, early_stopping=False, random_state=seed)
                  .fit(x[t==a],y[t==a]) for a in (0,1)]
        mu0,mu1 = (model.predict_proba(vx)[:,1] for model in models)
        brier = np.mean((vy-np.where(vt,mu1,mu0))**2)
        candidates.append((float(brier),depth,models))
    brier,depth,models = min(candidates, key=lambda c:c[0])
    return models, {"tree_depth":depth, "brier_observed":brier}

def aipw_prevented(y,t,mu0,mu1,e=E):
    """Pseudo-outcome for positive reduction in churn (control minus offer)."""
    if not 0 < e < 1:
        raise ValueError("propensity deve estar estritamente entre 0 e 1")
    return mu0-mu1 + (1-t)*(y-mu0)/(1-e) - t*(y-mu1)/e

def total_ci95(net):
    """Approximate paired influence-score interval, scaled to cohort totals."""
    n = len(net)
    total = float(net.sum())
    error = 1.96 * np.sqrt(n) * net.std(ddof=1)
    return [float(total-error), float(total+error)]

def experiment(seed=42):
    train, val, test = (simulate(ms,seed) for ms in (TRAIN,VALIDATION,TEST))
    models, tuning = fit(train[:3],val[:3],seed)
    x,t,y,p0,p1 = test
    n = len(y)
    mu0,mu1 = (model.predict_proba(x)[:,1] for model in models)
    k = round(FRACTION*n)
    # Masks do not access holdout outcomes, allocation, or oracle probabilities.
    masks = {"none":np.zeros(n,dtype=bool), "risk":select(mu0,k), "uplift":select(mu0-mu1,k)}
    phi = aipw_prevented(y,t,mu0,mu1)
    oracle = p0-p1
    raw_net = MARGIN*phi-COST
    oracle_net = MARGIN*oracle-COST
    policies = {}
    for name,mask in masks.items():
        net = mask*raw_net
        spend = int(mask.sum())*COST
        policies[name] = {
            "n_offers":int(mask.sum()),"n_in_trial_treatment":int(t[mask].sum()),
            "cost_total":spend,"predicted_saved":float((mu0-mu1)[mask].sum()),
            "estimated_saved_aipw":float(phi[mask].sum()), "oracle_saved":float(oracle[mask].sum()),
            "net_value_aipw":float(net.sum()),"ci95":total_ci95(net),
            "oracle_net_value":float(oracle_net[mask].sum()),
            "roi_aipw":float(net.sum()/spend) if spend else None,
        }
    signed = masks["uplift"].astype(int)-masks["risk"].astype(int)
    diff = signed*raw_net
    both = int((masks["risk"]&masks["uplift"]).sum())
    union = int((masks["risk"]|masks["uplift"]).sum())
    return {"seed":seed, "cohort_sizes":{"train":len(train[2]),"validation":len(val[2]),"test":n},
            "holdout_trial":{"n":n,"treatment_rate":float(t.mean()),
                             "churn_control":float(y[t==0].mean()),"churn_treatment":float(y[t==1].mean())},
            "capacity_fraction":FRACTION, "margin_per_saved":MARGIN, "cost_per_offer":COST,
            "validation_tuning":tuning,"policies":policies,
            "uplift_minus_risk":{"net_value_aipw":float(diff.sum()),"ci95":total_ci95(diff),
                                 "oracle_net_value":float((signed*oracle_net).sum())},
            "selection_overlap":{"both":both,"union":union,"jaccard":both/union}}

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--output",type=Path)
    args = cli.parse_args()
    report = json.dumps(experiment(args.seed),indent=2,ensure_ascii=False,allow_nan=False)
    if args.output:
        args.output.write_text(report+"\n",encoding="utf-8")
    else:
        print(report)

if __name__ == "__main__":
    main()
