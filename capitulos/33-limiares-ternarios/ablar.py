"""Cap. 32: ablação pareada de limiar fixo, adaptativo e fixo baixo."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

import torch
from torch.nn import functional as F

MODOS = ("fixo", "adaptativo", "fixo_baixo")
SEEDS = (11, 23, 37, 53, 67, 79)
TAU_IN, TAU_OUT = 2.0, 2.75
JANELA = 25
ATIVIDADE_MIN = 0.0001
FATOR = 0.90
PISO = 0.55
BASE_SHA = "9c011b939813527fe6255f5259c044dc9559a2b0"


def carregar_base(diretorio):
    f = Path(diretorio) / "laboratorio.py"
    spec = importlib.util.spec_from_file_location("laboratorio_cap32", f)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    return base, hashlib.sha256(f.read_bytes()).hexdigest()


class Limiar:
    """Só observa flips já ocorridos; o novo valor vale no passo seguinte."""
    def __init__(self, modo):
        if modo not in MODOS:
            raise ValueError("modo desconhecido")
        self.modo = modo
        self.escala = PISO if modo == "fixo_baixo" else 1.0
        self.atividades = []
        self.log = []

    def atual(self):
        return TAU_IN*self.escala, TAU_OUT*self.escala

    def observar(self, passo, frac, pode_mudar=True):
        self.atividades.append(frac)
        if len(self.atividades) != JANELA:
            return
        media = statistics.mean(self.atividades)
        anterior = self.escala
        if self.modo == "adaptativo" and pode_mudar and media < ATIVIDADE_MIN:
            self.escala = max(PISO, FATOR*self.escala)
        self.log.append(dict(ate_passo=passo, flip_rate_medio=media,
                             escala_na_janela=anterior, escala_proximo_passo=self.escala))
        self.atividades.clear()


def experimento(base, partes, voc, seed, modo, a):
    trn, val, test = partes
    torch.manual_seed(seed)
    modelo = base.Decoder(voc,a.contexto,a.largura,a.heads,a.blocos,"direto")
    adam = torch.optim.AdamW(modelo.parameters(), lr=a.lr, weight_decay=0.0)
    n = sum(math.prod(p.forma) for p in modelo.projecoes)
    rng = torch.Generator().manual_seed(52000+seed)
    treino_starts = torch.randint(len(trn)-a.contexto,(a.passos,a.batch),generator=rng)
    val_starts = torch.arange(0,min(len(val)-a.contexto,a.janelas_eval*a.contexto),a.contexto)
    test_starts = torch.arange(0,min(len(test)-a.contexto,a.janelas_eval*a.contexto),a.contexto)
    logger = Limiar(modo)
    flips, curva = [], []
    for i,s in enumerate(treino_starts,1):
        x,y = base.batch(trn,s,a.contexto)
        adam.zero_grad(set_to_none=True)
        logits = modelo(x)
        loss = F.cross_entropy(logits.flatten(0,1),y.flatten())
        loss.backward()
        beta = 1 - .01 * 10 ** (-float(i-1)/max(1,a.passos))
        tin, tout = logger.atual()
        flips.append(sum(p.trocar(beta,tin,tout) for p in modelo.projecoes))
        logger.observar(i,flips[-1]/n,pode_mudar=(i<a.passos))
        adam.step()
        if i in {1,a.passos//4,a.passos//2,a.passos*3//4,a.passos}:
            curva.append(dict(passo=i, **base.avaliar(modelo,val,val_starts,a)))
    holdout = base.avaliar(modelo,test,test_starts,a)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        inicial = base.Decoder(voc,a.contexto,a.largura,a.heads,a.blocos,"direto")
    delta = sum(int((p.trits()!=q.trits()).sum())
                for p,q in zip(modelo.projecoes,inicial.projecoes))
    zeros = sum(int((p.trits()==0).sum()) for p in modelo.projecoes)
    return dict(seed=seed, modo=modo, tokens_treino=a.passos*a.batch*a.contexto,
                trits=n, validacao=curva, teste=holdout,
                total_flips=sum(flips), flips_ultimos_10=sum(flips[-10:]),
                trits_diferentes_do_inicio=delta, fracao_zero=zeros/n,
                tau_final=logger.atual(), janelas=logger.log)


def resumo(rodadas):
    out={}
    fixo={r["seed"]:r["teste"]["nll"] for r in rodadas if r["modo"]=="fixo"}
    for modo in MODOS:
        rs=[r for r in rodadas if r["modo"]==modo]
        nll=[r["teste"]["nll"] for r in rs]
        deltas=[r["teste"]["nll"]-fixo[r["seed"]] for r in rs]
        media=statistics.mean(nll)
        out[modo]=dict(teste_nll_media=media, exp_teste_nll_media=math.exp(media),
                       teste_nll_dp=statistics.stdev(nll) if len(nll)>1 else None,
                       diferencas_pareadas_nll=deltas,
                       media_delta_nll_vs_fixo=statistics.mean(deltas),
                       sementes_que_melhoraram=sum(x<0 for x in deltas),
                       total_flips_media=statistics.mean(r["total_flips"] for r in rs),
                       flips_ultimos_10_media=statistics.mean(r["flips_ultimos_10"] for r in rs),
                       fracao_zero_media=statistics.mean(r["fracao_zero"] for r in rs),
                       trits_diferentes_do_inicio_media=statistics.mean(
                           r["trits_diferentes_do_inicio"] for r in rs))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dados",type=Path,required=True)
    p.add_argument("--base",type=Path,default=Path(__file__).resolve().parent.parent/"32-transformer-ternario")
    p.add_argument("--saida",type=Path,default=Path("resultados.json"))
    p.add_argument("--passos",type=int,default=400)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--contexto",type=int,default=64)
    p.add_argument("--largura",type=int,default=48)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--blocos",type=int,default=2)
    p.add_argument("--janelas-eval",type=int,default=96)
    p.add_argument("--lr",type=float,default=0.002)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    a=p.parse_args()
    if min(a.passos,a.batch,a.contexto,a.largura,a.heads,a.blocos,a.janelas_eval,a.threads)<=0 or a.largura%a.heads:
        p.error("Dimensões, passos e threads positivos; largura múltipla de heads.")
    if len(a.seeds)!=len(set(a.seeds)):
        p.error("As sementes não devem repetir.")
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(torch.float32)
    base, hash_base=carregar_base(a.base)
    partes,voc,sha=base.dados(a.dados)
    if min(map(len,partes))<=a.contexto:
        p.error("Arquivo precisa permitir janelas completas em cada split.")
    rodadas=[]
    for seed in a.seeds:
        for modo in MODOS:
            r=experimento(base,partes,voc,seed,modo,a)
            rodadas.append(r)
            print(f'{seed:3} {modo:10} teste={r["teste"]["nll"]:.4f}; flips={r["total_flips"]}',flush=True)
    dados=dict(ch32_commit=BASE_SHA,sha256_laboratorio_ch32=hash_base,sha256_corpus=sha,
               config={k:v for k,v in vars(a).items() if k not in ("dados","base","saida")},
               controlador=dict(janela=JANELA,tau_in=TAU_IN,tau_out=TAU_OUT,
                                atividade_min=ATIVIDADE_MIN,fator=FATOR,piso=PISO),
               torch=str(torch.__version__), execucoes=rodadas,resumo=resumo(rodadas))
    a.saida.write_text(json.dumps(dados,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
