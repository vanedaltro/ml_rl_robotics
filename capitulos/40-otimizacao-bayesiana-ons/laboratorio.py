"""Compare busca aleatória e BO para prever a carga diária do ONS (CPU)."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter
from statistics import median

import numpy as np
import scipy
import sklearn
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

HERE = Path(__file__).resolve().parent
FILES = {
    2024: "e2efd55f73617e1e2f4195681e69677eb785b3b948becd1e92f4f98deb7585b0",
    2025: "18d5f6ad9a8648c6758067fddd866ea5ab798a8e42b45679726b0d84a7ff91a6",
    2026: "13184519ace005623983064b6bd2a0435b043ec3f97c048809bb56efbd2e7f33",
}
DATES = np.array(("2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01", "2026-11-01"), dtype="datetime64[D]")
SEEDS = (11, 23, 42, 73, 101)
BUDGET, WARM = 12, 4
SPACE = dict(learning_rate=(.025,.05,.1,.2), max_leaf_nodes=(5,9,17,33),
             min_samples_leaf=(8,16,32), max_iter=(75,150,300))
POOL = [dict(zip(SPACE, x)) for x in itertools.product(*SPACE.values())]
# Quatro eixos em escala logarítmica, normalizados entre 0 e 1.
LOG = np.log(np.array([list(p.values()) for p in POOL]))
COORD = (LOG - LOG.min(axis=0)) / np.ptp(LOG, axis=0)


def read_snapshot(root):
    points = {}
    for year, expected in FILES.items():
        p = Path(root) / f"CARGA_ENERGIA_{year}.csv"
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Snapshot diferente do registrado: {p.name}.")
        with p.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, delimiter=";"):
                if row["id_subsistema"] != "SE":
                    continue
                key = date.fromisoformat(row["din_instante"])
                if row["nom_subsistema"] != "Sudeste/Centro-Oeste" or key in points:
                    raise ValueError("Nome de subsistema inesperado, ou data duplicada.")
                value = float(row["val_cargaenergiamwmed"])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Carga inválida em {key}.")
                points[key] = value
    days = sorted(points)
    if not days or days[0] != date(2024, 1, 1) or days[-1] != date(2026, 11, 30):
        raise ValueError("Período diferente do snapshot de referência.")
    if any(b - a != timedelta(days=1) for a, b in zip(days, days[1:])):
        raise ValueError("O snapshot tem lacunas.")
    return np.array(days, dtype="datetime64[D]"), np.array([points[d] for d in days])


def dataset(days, load):
    """Somente calendário alvo e 28 cargas até D−1. Não há média centrada."""
    j = np.arange(29, len(days))
    j = j[days[j] < DATES[-1]]
    window = np.lib.stride_tricks.sliding_window_view(load, 28)[j-28]
    d = days[j]
    cal = []
    for day in d.astype(object):
        year_day = day.timetuple().tm_yday - 1
        n = date(day.year, 12, 31).timetuple().tm_yday
        angle = 2 * math.pi * year_day / n
        cal.append([*(day.weekday() == k for k in range(7)), math.sin(angle), math.cos(angle)])
    x = np.column_stack([window, cal, *(window[:,-k:].mean(axis=1) for k in (7,14,28)),
                        *(window[:,-k:].std(axis=1) for k in (7,14,28))])
    return d, x, load[j], load[j-7]


def folds(d):
    """Expanding window: cada trimestre de 2025 é previsto com ajuste anterior."""
    return [(d < a, (d >= a) & (d < b)) for a,b in zip(DATES[:3], DATES[1:4])]


def ei(mu, sigma, best, xi=0.):
    """Expected improvement para MINIMIZAÇÃO, inclusive limite sigma=0."""
    delta = best - np.asarray(mu) - xi
    sigma = np.asarray(sigma)
    z = np.divide(delta, sigma, out=np.zeros_like(delta, dtype=float), where=sigma > 0)
    normal_pdf = np.exp(-.5 * z**2) / math.sqrt(2 * math.pi)
    return np.where(sigma > 0, np.maximum(0., delta * ndtr(z) + sigma * normal_pdf),
                    np.maximum(0., delta))


def fit_predict(i, x_train, residual_train, x_next):
    model = HistGradientBoostingRegressor(**POOL[i], loss="absolute_error",
                                           early_stopping=False, random_state=42)
    return model.fit(x_train, residual_train).predict(x_next)


def objective(i, x, residual, cv):
    """Recebe apenas período pré-teste. MAE ponderado pelo número de dias."""
    errors = [residual[va] - fit_predict(i, x[tr], residual[tr], x[va]) for tr,va in cv]
    return float(np.abs(np.concatenate(errors)).mean())


def select(method, order, evaluate):
    """Uma tentativa = três ajustes; candidatos nunca se repetem na execução."""
    tried, losses, trace = [], [], []
    for turn in range(BUDGET):
        expected = None
        if turn < WARM or method == "aleatoria":
            idx = int(order[turn])
        else:
            gp = GaussianProcessRegressor(
                kernel=Matern(length_scale=.45, nu=2.5), alpha=1e-5,
                normalize_y=True, optimizer=None)
            gp.fit(COORD[tried], losses)
            candidates = np.setdiff1d(np.arange(len(POOL)), tried)
            mu, sigma = gp.predict(COORD[candidates], return_std=True)
            values = ei(mu, sigma, min(losses))
            choice = int(np.argmax(values))
            idx, expected = int(candidates[choice]), float(values[choice])
        value = evaluate(idx)
        tried.append(idx)
        losses.append(value)
        trace.append(dict(tentativa=turn+1, candidato=idx, mae_validacao=value,
                          melhor_ate_agora=min(losses), ei=expected))
    return tried[int(np.argmin(losses))], trace


def describe(vals):
    return dict(mediana=median(vals), minimo=min(vals), maximo=max(vals))


def run(data_dir):
    d, x, y, baseline = dataset(*read_snapshot(data_dir))
    residual = y - baseline
    pre = d < DATES[3]
    cv = folds(d[pre])
    winners, logs, seconds = [], [], []
    # Não reutilizar ajustes entre métodos/sementes; todos pagam o mesmo nº de fits.
    for n, seed in enumerate(SEEDS):
        order = np.random.default_rng(seed).permutation(len(POOL))
        methods = ("aleatoria","bayesiana") if n % 2 == 0 else ("bayesiana","aleatoria")
        for method in methods:
            start = perf_counter()
            i, trace = select(method, order, lambda j: objective(j,x[pre],residual[pre],cv))
            seconds.append(dict(semente=seed, metodo=method, busca_segundos=perf_counter()-start))
            winners.append(dict(semente=seed, metodo=method, candidato=i, parametros=POOL[i],
                                mae_validacao=trace[-1]["melhor_ate_agora"]))
            logs.extend(dict(semente=seed, metodo=method, **row) for row in trace)
    # Todos os vencedores foram congelados antes da primeira avaliação no teste.
    for row in winners:
        pred = fit_predict(row["candidato"], x[pre], residual[pre], x[~pre])
        row["mae_teste"] = float(np.abs(residual[~pre] - pred).mean())
    report = dict(sementes=SEEDS, candidatos=len(POOL), grade=SPACE, orcamento=BUDGET,
                  aquecimento=WARM, ajustes_por_busca=BUDGET*len(cv), ajustes_finais_por_busca=1,
                  ajustes_busca_total=len(winners)*BUDGET*len(cv), ajustes_finais_total=len(winners),
                  cortes=[str(v) for v in DATES], blocos=[dict(treino=int(t.sum()), validacao=int(v.sum())) for t,v in cv],
                  n_pre_teste=int(pre.sum()), n_teste=int((~pre).sum()),
                  mae_semanal_teste=float(np.abs(residual[~pre]).mean()), vencedores=winners,
                  versoes=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))
    for field in ("mae_validacao", "mae_teste"):
        a = [v[field] for v in winners if v["metodo"]=="aleatoria"]
        b = [v[field] for v in winners if v["metodo"]=="bayesiana"]
        report[field] = dict(aleatoria=describe(a), bayesiana=describe(b),
                             diferenca_pareada_bayes_menos_aleatoria=describe([v-u for u,v in zip(a,b)]),
                             vitorias_aleatoria=sum(u<v-1e-8 for u,v in zip(a,b)),
                             vitorias_bayesiana=sum(v<u-1e-8 for u,v in zip(a,b)),
                             empates=sum(abs(u-v)<=1e-8 for u,v in zip(a,b)))
    return report, logs, seconds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dados", type=Path, default=HERE/"dados")
    p.add_argument("--saida", type=Path, default=HERE/"minha-execucao")
    args = p.parse_args()
    report, logs, seconds = run(args.dados)
    args.saida.mkdir(parents=True, exist_ok=True)
    for name, obj in (("metricas.json",report),("tempos.json",seconds)):
        (args.saida/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    with (args.saida/"tentativas.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)
    print(json.dumps({k:report[k] for k in ("mae_semanal_teste","mae_validacao","mae_teste")},indent=2))


if __name__ == "__main__":
    main()
