"""Monitoramento de fraude sintética: contrato, deriva, rótulos e decisões."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from random import Random

IDADE_MATURA = 14
LIMIAR = .60
DIAS = (0, 7, 14, 21, 28, 35)
NOMES = ("referencia", "deriva_sem_regressao", "quebra_contrato",
         "regressao_release", "mudanca_1", "mudanca_2")


@dataclass(frozen=True)
class Evento:
    dia: int
    valor: float
    risco: float | None
    fraude: bool
    rotulo_disponivel: int
    release: str


def eventos(seed=2026, n=1500):
    """Reusa a mesma base de sinais por coorte para isolar cada efeito didático."""
    rng = Random(seed)
    base = [(rng.lognormvariate(4.3, .65), rng.random(), rng.random(), rng.random())
            for _ in range(n)]
    for i, dia in enumerate(DIAS):
        for j, (valor, risco, ruido, troca) in enumerate(base):
            # A partir do dia 28, uma nova modalidade concentra risco na
            # faixa antes considerada segura. Nenhuma alteração de release.
            depende_de = 1. - risco if i >= 4 else risco
            p = .16 if depende_de >= LIMIAR else .015
            fraude = ruido < p
            ev = Evento(dia, valor * (2.5 if i == 1 else 1.), risco,
                        fraude, dia + (14 if fraude else 3), "v2" if i == 3 else "v1")
            if i == 2 and j % 50 == 0:
                ev = replace(ev, risco=None if troca < .5 else 1.5)
            yield ev


def erro_contrato(e):
    if not math.isfinite(e.valor) or e.valor <= 0:
        return "valor_invalido"
    if e.risco is None:
        return "risco_ausente"
    if not math.isfinite(e.risco) or not 0. <= e.risco <= 1.:
        return "risco_invalido"
    if e.release not in ("v1", "v2"):
        return "release_desconhecido"
    return None


def alertas(e, release):
    """Chamado apenas com linha válida. O modelo anterior segue em sombra."""
    if erro_contrato(e):
        raise ValueError("evento viola contrato")
    score = e.risco if release == "v1" else e.risco * .35
    return score >= LIMIAR


def histograma(valores):
    contagem = [0] * 4
    for valor in valores:
        contagem[sum(valor >= limite for limite in (50, 100, 200))] += 1
    total = sum(contagem)
    return [x / total for x in contagem] if total else None


def distancia_tv(a, b):
    """A distância de variação total vai de 0 (igual) a 1 (disjunta)."""
    if a is None or b is None:
        return None
    return .5 * sum(abs(x - y) for x, y in zip(a, b))


def painel_desempenho(linhas, release=None):
    vp = fp = fn = vn = 0
    for e in linhas:
        positivo = alertas(e, release or e.release)
        vp += positivo and e.fraude
        fp += positivo and not e.fraude
        fn += not positivo and e.fraude
        vn += not positivo and not e.fraude
    return {"vp": vp, "fp": fp, "fn": fn, "vn": vn,
            "precisao": vp / (vp + fp) if vp + fp else None,
            "recall": vp / (vp + fn) if vp + fn else None,
            "custo_ilustrativo": 15 * fp + 250 * fn}


def retrato(evs, referencia, as_of):
    """As-of: somente eventos ocorridos e rótulos disponíveis naquela data."""
    dia = evs[0].dia
    falhas = Counter(r for e in evs if (r := erro_contrato(e)))
    validos = [e for e in evs if not erro_contrato(e)]
    conhecidos = [e for e in validos if e.rotulo_disponivel <= as_of]
    elegivel = as_of - dia >= IDADE_MATURA and len(conhecidos) == len(validos)
    release = evs[0].release
    s = {
        "dia": dia, "release": release, "eventos": len(evs),
        "falhas_contrato": dict(falhas), "roteadas_revisao": sum(falhas.values()),
        "linhas_validas": len(validos),
        "tv_valor": distancia_tv(referencia, histograma(e.valor for e in validos)),
        "taxa_alerta": sum(alertas(e, release) for e in validos) / len(validos) if validos else None,
        "taxa_alerta_sombra_v1": sum(alertas(e, "v1") for e in validos) / len(validos)
        if validos and release != "v1" else None,
        "rotulos_disponiveis": len(conhecidos),
        "rotulos_cobertura": len(conhecidos) / len(validos) if validos else None,
        "estado_rotulos": "maduro" if elegivel else "pendente",
        "desempenho": painel_desempenho(conhecidos) if elegivel and validos else None,
        "fallback_v1_mesmas_linhas": painel_desempenho(conhecidos, "v1")
        if elegivel and validos and release != "v1" else None,
    }
    return s


def classificar(coortes):
    """Sugestões didáticas somente. Não executa rollback nem retreino."""
    consecutivas = 0
    recall_ref = None
    for c in coortes:
        perf = c["desempenho"]
        fb = c["fallback_v1_mesmas_linhas"]
        recall = perf["recall"] if perf else None
        if c["cenario"] == "referencia" and recall is not None:
            recall_ref = recall
        queda = recall is not None and recall_ref is not None and recall_ref - recall >= .20
        if c["falhas_contrato"]:
            acao = "corrigir_pipeline_e_revisar_linhas_rejeitadas"
            consecutivas = 0
        elif fb and perf and fb["custo_ilustrativo"] < perf["custo_ilustrativo"] and queda:
            acao = "candidato_a_rollback_validar_fallback"
            consecutivas = 0
        elif c["release"] != "v1" and perf is None and c["taxa_alerta"] == 0.:
            acao = "investigar_release_e_comparar_sombra_sem_concluir_desempenho"
            consecutivas = 0
        elif queda:
            consecutivas += 1
            acao = "candidato_a_retreino_com_validacao_temporal" if consecutivas >= 2 else "investigar_queda"
        elif perf is None:
            acao = "investigar_deriva_e_aguardar_rotulos" if (c["tv_valor"] or 0) > .20 else "aguardar_rotulos"
            consecutivas = 0
        elif (c["tv_valor"] or 0) > .20:
            acao = "investigar_deriva_sem_evidencia_de_piora"
            consecutivas = 0
        else:
            acao = "manter_monitoramento"
            consecutivas = 0
        c["acao_sugerida"] = acao
    return coortes


def experimento(as_of, seed=2026, n=1500):
    referencia = None
    coortes = []
    dados = list(eventos(seed, n))
    for dia, nome in zip(DIAS, NOMES):
        if dia > as_of:
            continue
        ev = [e for e in dados if e.dia == dia]
        if referencia is None:
            referencia = histograma(e.valor for e in ev if not erro_contrato(e))
        c = retrato(ev, referencia, as_of)
        c["cenario"] = nome
        coortes.append(c)
    return {"as_of_dia": as_of, "seed": seed, "eventos_por_coorte": n,
            "maturidade_dias": IDADE_MATURA, "limiar": LIMIAR,
            "custos_ilustrativos": {"fp": 15, "fn": 250},
            "coortes": classificar(coortes)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--as-of", type=int, default=49, help="Data simulada em dias (zero = início).")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--saida", type=Path)
    a = p.parse_args()
    if a.as_of < 0 or a.n < 100:
        p.error("use --as-of >= 0 e --n >= 100")
    resultado = json.dumps(experimento(a.as_of, a.seed, a.n),
                           ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if a.saida:
        a.saida.write_text(resultado, encoding="utf-8")
    else:
        print(resultado, end="")


if __name__ == "__main__":
    main()
