"""Laboratório de transferência: modelo sagital didático, sem hardware nem PPO."""
from collections import deque
from dataclasses import dataclass
from itertools import product
import argparse
import json
import math
import random
import statistics

DT = 0.02

@dataclass(frozen=True)
class Mundo:
    massa: float
    tracao: float
    atraso: int
    vies: float
    ruido: float
    impulso: float
    inicial: float

def amostrar(n, seed, faixa):
    """O mesmo mundo e a mesma sequência de ruído valem para todos os candidatos."""
    rng = random.Random(seed)
    return [Mundo(1+rng.uniform(-0.2,0.2)*faixa,
                  1-rng.uniform(0,0.50)*faixa,
                  round(rng.uniform(0,5)*faixa),
                  rng.uniform(-0.025,0.025)*faixa, 0.10*faixa,
                  rng.uniform(-0.65,0.65),rng.uniform(-0.16,0.16))
            for _ in range(n)]

def rodar(ganhos, mundo, seed, segundos=5):
    """Modelo reduzido: theta'' = 8 sin(theta) - tração * u / massa."""
    theta, giro = mundo.inicial, 0.0
    fila = deque([0.0]*mundo.atraso)
    rng = random.Random(seed)
    ss, esforco, passos = 0.0, 0.0, round(segundos/DT)
    for k in range(passos):
        if k == 50:
            giro += mundo.impulso
        medido = theta + mundo.vies + rng.gauss(0, mundo.ruido*.1)
        gyro = giro + rng.gauss(0, mundo.ruido)
        u = max(-6.0, min(6.0, ganhos[0]*medido + ganhos[1]*gyro))
        fila.append(u)
        aplicado = fila.popleft()
        giro += DT*(8*math.sin(theta) - mundo.tracao*aplicado/mundo.massa)
        theta += DT*giro
        ss += theta**2
        esforco += aplicado**2
        if abs(theta) > 0.6:
            return True, math.sqrt(ss/(k+1)), esforco/(k+1)
    return False, math.sqrt(ss/passos), esforco/passos

def avaliar(ganhos, mundos, seed):
    r = [rodar(ganhos,w,seed+i) for i,w in enumerate(mundos)]
    return dict(quedas=sum(t[0] for t in r), mundos=len(r),
                rms_rad=statistics.fmean(t[1] for t in r),
                comando_quadratico=statistics.fmean(t[2] for t in r))

def ajustar(mundos):
    def custo(g):
        r = avaliar(g,mundos,1100)
        return r["quedas"], r["rms_rad"]+0.035*r["comando_quadratico"]
    return min(product(range(9,52,3),(2,4,6,8,10,12,14)),key=custo)

def comparar(n=32):
    nominal = ajustar(amostrar(12,5,0))
    variado = ajustar(amostrar(12,5,1))
    return {nome: {"ganhos": ganhos,
                  "nominal":avaliar(ganhos,amostrar(n,203,0),4000),
                  "variado":avaliar(ganhos,amostrar(n,203,1),4000),
                  "estresse":avaliar(ganhos,amostrar(n,203,1.5),4000)}
            for nome,ganhos in (("ajuste_nominal",nominal),("ajuste_variado",variado))}

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mundos",type=int,default=32)
    n=p.parse_args().mundos
    if n<1:
        p.error("--mundos precisa ser positivo")
    print(json.dumps(comparar(n),indent=2))
