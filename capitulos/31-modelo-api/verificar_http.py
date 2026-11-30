"""Testa as duas APIs em HTTP de verdade e mede latência em loopback."""
import argparse
from collections import defaultdict
import json
import math
import os
import platform
from pathlib import Path
from time import perf_counter_ns

import httpx

BASE = Path(__file__).parent
DETAIL = {"detail": "transação inválida"}


def validate_response(response, expected, artifact):
    response.raise_for_status()
    body = response.json()
    for field in ("model_version", "preprocessing_version", "decision_version", "threshold"):
        assert body[field] == artifact[field], (field, body[field])
    err = abs(body["score"] - expected["score"])
    assert err <= 1e-12, err
    assert body["decision"] == expected["decision"], body
    return err


def invalid(payload):
    first = next(iter(payload))
    missing = {k: v for k, v in payload.items() if k != first}
    return [missing, {**payload, "extra": 1}, {**payload, "valor": True},
            {**payload, "valor": "15"}, {**payload, "valor": -1}, {**payload, "valor": None},
            {**payload, "dispositivo_novo": 2}, {**payload, "tentativas_ultima_hora": .5}, []]


def percentile(samples, p):
    return sorted(samples)[math.ceil(len(samples) * p) - 1] / 1e6


def run(urls, n, rounds):
    root = BASE / "artifacts"
    cases = json.loads((root / "referencia-teste.json").read_text())
    artifact = json.loads((root / "fraud-v1.json").read_text())
    with httpx.Client(timeout=5, trust_env=False) as client:
        payload = cases[0]["input"]
        results = {}
        for name, url in urls.items():
            health = client.get(url + "/health")
            health.raise_for_status()
            assert health.json() == {"status": "ok", **{k: artifact[k] for k in
                                      ("model_version", "preprocessing_version", "decision_version")}}
            url += "/predict/fraud"
            errors = [validate_response(client.post(url, json=row["input"]), row, artifact) for row in cases]
            bad = [client.post(url, json=data) for data in invalid(payload)]
            bad += [client.post(url, content='{"a":', headers={"Content-Type": "application/json"}),
                    client.post(url, content=json.dumps(payload), headers={"Content-Type": "text/plain"})]
            assert all(x.status_code == 422 for x in bad), [x.status_code for x in bad]
            results[name] = {"casos": len(cases), "decisoes_coincidentes": len(cases),
                             "erro_maximo_score": max(errors), "invalidos_422": len(bad)}
        # Mesmo corpo serializado, um cliente e uma requisição por vez.
        wire = [json.dumps(row["input"]).encode() for row in cases]
        headers = {"Content-Type": "application/json"}
        lat = defaultdict(list)
        names = list(urls)
        for turn in range(rounds):
            for name in (names if turn % 2 == 0 else names[::-1]):
                url = urls[name] + "/predict/fraud"
                for body in wire[:100]:
                    client.post(url, content=body, headers=headers).raise_for_status()
                samples = []
                for i in range(n):
                    start = perf_counter_ns()
                    response = client.post(url, content=wire[i % len(wire)], headers=headers)
                    elapsed = perf_counter_ns() - start
                    response.raise_for_status()
                    samples.append(elapsed)
                lat[name].append(samples)
        for name, runs in lat.items():
            results[name].update({"n_por_rodada": n,
                                  "latencia_por_rodada_ms": [
                                      {"p50": percentile(samples, .5), "p95": percentile(samples, .95),
                                       "p99": percentile(samples, .99)} for samples in runs],
                                  "latencia_agregada_ms": {
                                      f"p{p}": percentile(sum(runs, []), p / 100) for p in (50, 95, 99)}})
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    return {"ambiente": {"sistema": platform.platform(), "cpu": cpu, "python": platform.python_version(),
                         "cpu_logicas_visiveis": os.cpu_count()},
            "protocolo": {"transporte": "HTTP keep-alive, loopback, cliente síncrono, sem concorrência",
                          "rodadas": rounds, "aquecimento_por_rodada": 100,
                          "inclui": "HTTP + leitura da resposta; excluso parse JSON da resposta"},
            "apis": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", default="http://127.0.0.1:8000")
    p.add_argument("--rust", default="http://127.0.0.1:8001")
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--rodadas", type=int, default=4)
    p.add_argument("--saida", type=Path, default=BASE / "resultados-http.json")
    args = p.parse_args()
    if min(args.n, args.rodadas) < 1:
        p.error("n e rodadas devem ser positivos")
    args.saida.write_text(json.dumps(run({"FastAPI": args.python, "Axum": args.rust}, args.n, args.rodadas),
                                     indent=2, ensure_ascii=False, allow_nan=False) + "\n")
