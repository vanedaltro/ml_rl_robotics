"""Renderiza os gráficos da execução sem retreinar ou depender de rede."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

from benchmark import ALGORITHMS, PROFILES, TRAIN_SEEDS

COLORS = dict(PPO="#2867b1", SAC="#007869", TD3="#a7432a")
INK, SUB, BG = "#10243e", "#475b74", "#f4f7fc"
plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":BG,
                     "axes.facecolor":BG,"text.color":INK,"axes.labelcolor":INK,
                     "axes.edgecolor":"#bac7d8","xtick.color":SUB,"ytick.color":SUB})


def save(fig, out, name):
    fig.savefig(out / (name+".png"), dpi=156, facecolor=BG)
    plt.close(fig)


def banner(fig, label, title, subtitle, foot):
    fig.text(.07,.935,label,fontsize=11,color=COLORS["PPO"],weight="bold")
    fig.text(.07,.85,title,fontsize=25,weight="bold")
    fig.text(.07,.78,subtitle,fontsize=11,color=SUB)
    fig.text(.07,.055,foot,fontsize=8.5,color=SUB)


def design(out, protocol):
    fig, ax = plt.subplots(figsize=(10,5.3))
    ax.set_position((.07,.14,.86,.57))
    ax.set_xlim(0,10); ax.set_ylim(0,4); ax.axis("off")
    label = f"{len(protocol['training'])} treinos · {protocol['training'][0]['interactions']:,} interações por treino".replace(",",".")
    banner(fig,"ROBÓTICA COM RODAS  /  LABORATÓRIO",
           "PPO × SAC × TD3: quem cabe em 10 ms?",
           "Um carrinho-pêndulo. Três maneiras de aprender a mesma ação contínua.",
           "MuJoCo + Stable-Baselines3 (PyTorch)  ·  CPU  ·  Sem teste em robô físico")
    ax.plot([.07,2.85],[.8,.8],lw=2,color=INK)
    ax.add_patch(FancyBboxPatch((.75,1.03),1.45,.42,boxstyle="round,pad=.08",color="#cbdaee"))
    for x in (1.03,1.9):
        ax.add_patch(Circle((x,.9),.12,color=INK))
    ax.plot([1.46,2.21],[1.47,3.24],lw=5,color=COLORS["TD3"],solid_capstyle="round")
    ax.plot([1.46,1.46],[1.44,3.3],ls=":",color=SUB)
    ax.annotate("",(2.96,1.25),(2.35,1.25),arrowprops={"arrowstyle":"<->","color":INK})
    ax.text(2.655,1.37,"±15 N",ha="center",va="bottom",fontsize=9)
    ax.text(.24,.33,"5 subpassos de 2 ms",fontsize=10,color=SUB)
    ax.annotate("",(3.52,2.46),(2.66,2.46),arrowprops={"arrowstyle":"->","color":SUB})
    for k,(method,hint) in enumerate(zip(ALGORITHMS,("Rollouts recentes","Replay + entropia","Replay + ator atrasado"))):
        y = 3.24 - k*1.07
        ax.add_patch(FancyBboxPatch((3.63,y-.55),2.9,.74,boxstyle="round,pad=.1",facecolor="white",edgecolor="#c0ccda"))
        ax.text(3.83,y-.06,method,color=COLORS[method],fontsize=12,weight="bold")
        ax.text(3.83,y-.37,hint,fontsize=9,color=SUB)
    ax.annotate("",(7.33,2.46),(6.76,2.46),arrowprops={"arrowstyle":"->","color":SUB})
    ax.text(7.47,3.13,"Teste separado",fontsize=12,weight="bold")
    for k,txt in enumerate(("Recompensa e quedas","Força RMS em newtons","Latência p99 e > 10 ms")):
        ax.text(7.47,2.52-k*.50,txt,fontsize=9.5,color=SUB)
    ax.text(3.66,.23,label,fontsize=9.1,color=SUB)
    save(fig,out,"01-protocolo")


def data_plot(out, episodes, latency, protocol):
    seeds = sorted({int(r["train_seed"]) for r in episodes})
    methods = [m for m in ALGORITHMS if any(r["algorithm"]==m for r in episodes)]
    summary = {}
    fig, axs = plt.subplots(2,2,figsize=(10,6.75))
    banner(fig,"RESULTADOS  /  DISTRIBUIÇÃO POR SEMENTE",
           "Recompensa, falhas, esforço e prazo",
           "Cada ponto representa uma semente de treino. N = nominal; E = estresse.",
           "Falha = saída do trilho. Força RMS só entre episódios sem falha, com horizonte completo.")
    fig.subplots_adjust(left=.095,right=.96,bottom=.16,top=.71,wspace=.31,hspace=.63)
    for i,m in enumerate(methods):
        summary[m]={}
        for j,p in enumerate(PROFILES):
            p_rows = [r for r in episodes if r["algorithm"]==m and r["profile"]==p]
            byseed = [[r for r in p_rows if int(r["train_seed"])==s] for s in seeds]
            reductions = []
            for rs in byseed:
                full = [r for r in rs if not (int(r["rail_exit"]) or int(r["invalid"]))]
                reductions.append((np.mean([float(r["return"]) for r in rs]),
                                   np.mean([int(r["rail_exit"]) for r in rs])*100,
                                   np.mean([float(r["force_rms_n"]) for r in full]) if full else None))
            pos = 3*i+j
            for k in range(3):
                vals = [t[k] for t in reductions if t[k] is not None]
                if not vals:
                    axs.flat[k].text(pos,.06,"s/d",ha="center",transform=axs.flat[k].get_xaxis_transform(),fontsize=8)
                    continue
                axs.flat[k].scatter(pos+np.linspace(-.16,.16,len(vals)), vals,
                                    facecolors=COLORS[m] if j==0 else BG,edgecolors=COLORS[m],s=28,zorder=3)
                pooled = ([float(r["force_rms_n"]) for r in p_rows
                           if not (int(r["rail_exit"]) or int(r["invalid"]))] if k == 2 else vals)
                axs.flat[k].hlines(np.mean(pooled),pos-.28,pos+.28,color=COLORS[m],lw=2,zorder=4)
            full = [r for r in p_rows if not (int(r["rail_exit"]) or int(r["invalid"]))]
            summary[m][p] = dict(episodes=len(p_rows), return_mean=float(np.mean([v[0] for v in reductions])),
                return_seed_sd=float(np.std([v[0] for v in reductions],ddof=1)) if len(seeds)>1 else None,
                rail_exits=sum(int(r["rail_exit"]) for r in p_rows),
                invalid=sum(int(r["invalid"]) for r in p_rows),
                settled=sum(int(r["settled_last_second"]) for r in p_rows),
                full_episodes=len(full),
                force_rms_survivors_n=float(np.mean([float(r["force_rms_n"]) for r in full])) if full else None,
                by_seed=[dict(seed=s,return_mean=float(t[0]),rail_pct=float(t[1]),
                              force_rms_survivors_n=float(t[2]) if t[2] is not None else None)
                         for s,t in zip(seeds,reductions)])
        ls = [r for r in latency if r["algorithm"]==m]
        p99s = [float(r["p99_us"]) / 1000 for r in ls]
        axs.flat[3].scatter(i+np.linspace(-.13,.13,len(ls)),p99s,color=COLORS[m],s=29,zorder=3)
        axs.flat[3].hlines(np.median(p99s),i-.22,i+.22,color=COLORS[m],lw=2)
        summary[m]["latency"] = dict(samples=sum(int(r["n"]) for r in ls),
            p50_median_us=float(np.median([float(r["p50_us"]) for r in ls])),
            p99_median_us=float(np.median([float(r["p99_us"]) for r in ls])),
            max_us=max(float(r["max_us"]) for r in ls),over_10ms=sum(int(r["over_10ms"]) for r in ls))
    for idx,(ax,title) in enumerate(zip(axs.flat,("Retorno por episódio","Saídas do trilho (%)","Força RMS (N)","p99 por decisão (ms, log)"))):
        ax.set_title(title,loc="left",fontsize=11,weight="bold")
        ax.grid(axis="y",alpha=.38); ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        if idx<3:
            ax.set_xticks([3*i+j for i in range(len(methods)) for j in range(2)],
                          [f"{a}\n{t}" for a in methods for t in ("N","E")],fontsize=8)
        else:
            ax.set_xticks(range(len(methods)),methods,fontsize=8)
            ax.set_yscale("log")
            ax.axhline(10,color="#a7432a",ls="--",lw=1)
            ax.set_ylim(top=20)
            ax.text(.98,10,"10 ms ",va="bottom",ha="right",fontsize=8,color=COLORS["TD3"],transform=ax.get_yaxis_transform())
    save(fig,out,"02-resultados")
    return summary


def feed_card(out, summary):
    fig, ax = plt.subplots(figsize=(10,5.8))
    one_count = sum(m["latency"]["samples"] for m in summary.values())
    misses = sum(m["latency"]["over_10ms"] for m in summary.values())
    total = sum(p["episodes"] for m in summary.values() for p in (m["nominal"],m["stress"]))
    settled = sum(p["settled"] for m in summary.values() for p in (m["nominal"],m["stress"]))
    banner(fig,"ROBÓTICA COM RODAS  /  PPO × SAC × TD3",
           "Decidir rápido não basta",
           "Quanto cada agente fez com o mesmo orçamento de interações?",
           "Carrinho-pêndulo MuJoCo · Latência só do cálculo da ação; não do laço real.")
    fig.delaxes(ax)
    for x,color,big,title,small in (
        (.072,COLORS["PPO"],f"{misses}/{one_count:,}".replace(",","."),"chamadas acima de 10 ms","Cálculo da ação em CPU"),
        (.520,COLORS["TD3"],f"{settled}/{total:,}".replace(",","."),"episódios estabilizados","Faixa de equilíbrio no último segundo"),
    ):
        fig.add_artist(FancyBboxPatch((x,.23),.408,.42,boxstyle="round,pad=.01",
                                     transform=fig.transFigure,facecolor="white",edgecolor="#c4d2e1"))
        fig.text(x+.027,.47,big,fontsize=32,weight="bold",color=color)
        fig.text(x+.027,.373,title,fontsize=11.3,weight="bold")
        fig.text(x+.027,.302,small,fontsize=8.3,color=SUB)
    save(fig,out,"03-post")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    proto=json.loads((a.runs/"protocol.json").read_text())
    def read(name):
        with (a.runs/name).open() as f:
            return list(csv.DictReader(f))
    design(a.out,proto)
    s=data_plot(a.out,read("episodes.csv"),read("latency.csv"),proto)
    feed_card(a.out,s)
    (a.out/"summary.json").write_text(json.dumps(s,indent=2)+"\n")


if __name__=="__main__":
    main()
