"""Executa o contrato de deploy sobre o MuJoCo CPU (sem interface de hardware)."""
import json
from pathlib import Path
import sys
from math import cos, radians, sin
from time import perf_counter

import mujoco

from replay import DT, Supervisor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "base"))
from wheel_biped import CONTROL_DT, apply_action, load_model, observe, pd_action, reset_model

def executar():
    # O período nominal é configurado pela física, não por sleep neste teste.
    assert DT == CONTROL_DT
    m=load_model()
    d=mujoco.MjData(m)
    reset_model(m,d,pitch=radians(2))
    s=Supervisor()
    instantes=[]
    for k in range(26):
        obs=list(observe(m,d,(0,0),s.ultimo))
        if k == 25:
            # Injeta uma leitura de inclinação no supervisor; não inclina o MuJoCo.
            obs[:3]=[sin(.70),0,-cos(.70)]
        t0=perf_counter()
        # PD de referência usa estado interno, portanto não é ator de produção.
        acao=s.passo(obs,lambda _: pd_action(m,d),decorrido=0)
        instantes.append(1000*(perf_counter()-t0))
        if s.falha:
            return dict(decisoes_aplicadas=k,tempo_simulado_s=round(d.time,4),
                        falha_injetada=(k==25),falha=s.falha,
                        supervisor_e_pd_max_ms=max(instantes))
        apply_action(m,d,acao)
    raise RuntimeError("A falha injetada não interrompeu o laço")

if __name__=="__main__":
    print(json.dumps(executar(),indent=2,ensure_ascii=False))
