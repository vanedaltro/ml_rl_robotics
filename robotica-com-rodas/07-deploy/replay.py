"""Reproduz um laço supervisório de 50 Hz somente em memória, sem IO de hardware."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import acos, cos, isfinite, sin

DT = 0.02
NOBS, NACT = 24, 6
NEUTRO = (0.0,) * NACT

def clip(x, lim):
    return max(-lim, min(lim,x))

def finito(xs, n):
    return len(xs) == n and all(isfinite(x) for x in xs)

def observacao(gravidade, giro, angulos, velocidade, comando, anterior):
    """Ordem usada pelo contrato didático: 3+3+4+6+2+6 = 24."""
    campos = zip((gravidade,giro,angulos,velocidade,comando,anterior),(3,3,4,6,2,6))
    if not all(finito(xs,n) for xs,n in campos):
        raise ValueError("observação inválida")
    return tuple(gravidade)+tuple(giro)+tuple(angulos)+tuple(.1*v for v in velocidade)+tuple(comando)+tuple(anterior)

@dataclass
class Supervisor:
    ultimo: tuple = NEUTRO
    atrasos: int = 0
    falha: str | None = field(default=None, init=False)
    instante: int = 0

    def travar(self, motivo):
        self.falha = motivo
        self.ultimo = NEUTRO
        return self.ultimo

    def passo(self, obs, executar_ator, decorrido):
        if self.falha:
            return NEUTRO
        if not isfinite(decorrido) or decorrido < 0:
            return self.travar("tempo inválido")
        self.atrasos = (self.atrasos+1) if decorrido>DT else 0
        if self.atrasos >= 3:
            return self.travar("três atrasos consecutivos")
        if not finito(obs,NOBS):
            return self.travar("observação inválida")
        g = sum(x*x for x in obs[:3])**0.5
        if not 0.5 <= g <= 1.5:
            return self.travar("gravidade inválida")
        if acos(clip(-obs[2]/g,1)) > .60:
            return self.travar("inclinação excessiva")
        try:
            bruto=tuple(executar_ator(obs))
            valido=finito(bruto,NACT)
        except (ArithmeticError, TypeError, ValueError, RuntimeError):
            valido=False
        if not valido:
            return self.travar("saída do ator inválida")
        rampa=min(1,self.instante*DT/2)
        alvos=[clip(a,1)*(rampa if i<4 else 1) for i,a in enumerate(bruto)]
        self.ultimo=tuple(velho+clip(a-velho,.5) for a,velho in zip(alvos,self.ultimo))
        self.instante+=1
        return self.ultimo

def ator_de_teste(obs):
    """Um ator fixo para testar o contrato, não uma política PPO exportada."""
    roda=clip(-2*obs[0]-.15*obs[4],1)
    return (.2,-.2,.2,-.2,roda,roda)

def replay():
    s=Supervisor()
    log=[]
    for k in range(16):
        inclinacao=.15 if k<12 else .70
        obs=observacao((sin(inclinacao),0,-cos(inclinacao)),(0,0,0),
                       (0,)*4,(0,)*6,(0,0),s.ultimo)
        a=s.passo(obs,ator_de_teste,.003)
        log.append(dict(passo=k,acao=a,falha=s.falha))
    return log

if __name__=="__main__":
    print(json.dumps(replay(),indent=2,ensure_ascii=False))
