"""Render the explanatory cards and test results (matplotlib optional)."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, patches as p
from matplotlib.ticker import FuncFormatter

parser=argparse.ArgumentParser()
parser.add_argument("--dados", type=Path)
parser.add_argument("--saida", type=Path, default=Path("figuras"))
a=parser.parse_args()
a.saida.mkdir(parents=True,exist_ok=True)
BG='#f3f7fc'; INK='#142c45'; MUTE='#455d76'; BLUE='#295CB8'; TEAL='#087871'; RUST='#AC502A'; LINE='#dbe5ef'
def base(k,title,sub):
    fig,ax=plt.subplots(figsize=(12,6.27),dpi=120)
    fig.patch.set_facecolor(BG); ax.set_position([0,0,1,1])
    ax.set(xlim=(0,12),ylim=(0,6.27)); ax.axis('off')
    ax.text(.64,5.72,f'VÂNIA DALTRO   /   MACHINE LEARNING NA PRÁTICA   /   {k}',fontsize=10.5,weight='bold',color=TEAL)
    ax.text(.61,5.00,title,fontsize=32,weight='bold',color=INK)
    ax.text(.64,4.59,sub,fontsize=13,color=MUTE)
    return fig,ax
def card(ax,x,label,body,c):
    ax.add_patch(p.FancyBboxPatch((x,2.03),3.21,1.86,boxstyle='round,pad=.05,rounding_size=.16',fc='white',ec=LINE))
    ax.text(x+.22,3.41,label,fontsize=16.5,weight='bold',color=c)
    ax.text(x+.22,3.02,body,fontsize=12,va='top',linespacing=1.46,color=INK)
def render(fig,name):
    fig.savefig(a.saida/name,facecolor=BG)
    plt.close(fig)
f,ax=base('01','Fraude sintética: além da acurácia','Três modelos tabulares. A mesma base. Um custo diferente para cada erro.')
for x,l,b,c in [
    (.68,'Regressão logística','Combina sinais de risco\nem um score simples.',TEAL),
    (4.39,'Gradient boosting','Combina árvores que\ncapturam interações.',BLUE),
    (8.1,'MLP','Aprende combinações\ncom camadas densas.',RUST),
]: card(ax,x,l,b,c)
ax.text(.68,.97,'Precisão + recall + custo dos erros',fontsize=19,weight='bold',color=INK)
render(f,'01-capa.png')
f,ax=base('02','Do score à decisão','O limiar escolhido na validação fica congelado antes do teste.')
for x,l,b,c in [
    (.68,'01  TREINO','Ajusta parâmetros\ne pré-processamento.',TEAL),
    (4.39,'02  VALIDAÇÃO','Escolhe um limiar\npor modelo pelo custo.',BLUE),
    (8.1,'03  TESTE','Mede o resultado\nsem ajustar nada.',RUST),
]: card(ax,x,l,b,c)
for x in [3.94,7.65]:
    ax.annotate('',xy=(x+.39,2.96),xytext=(x,2.96),arrowprops=dict(arrowstyle='-|>',lw=1.5,color=MUTE))
ax.text(.68,.97,'Custo total = custo dos alarmes falsos + custo das fraudes perdidas',fontsize=15,weight='bold',color=INK)
render(f,'02-protocolo.png')
if a.dados:
    dados=json.loads(a.dados.read_text())
    rows=[{'nome': {'Regressão logística':'Logística'}.get(nome,nome),
           'precision': r['teste_escolhido']['precisao'] or 0.0,
           'recall': r['teste_escolhido']['recall'],
           'fp_cost': r['teste_escolhido']['custo_fp'],
           'fn_cost': r['teste_escolhido']['custo_fn']}
          for nome,r in dados['modelos'].items()]
    f,ax=base('03','O que aconteceu no teste','Limiar de cada modelo escolhido na validação. Dados e custos simulados.')
    left=f.add_axes([.17,.20,.29,.47],facecolor=BG)
    right=f.add_axes([.64,.20,.30,.47],facecolor=BG)
    labels=[r['nome'] for r in rows]; ys=list(range(len(rows)))
    for panel in (left,right):
        panel.set_yticks(ys,labels)
        panel.invert_yaxis(); panel.grid(axis='x',alpha=.23)
        panel.set_axisbelow(True)
        panel.tick_params(length=0,labelsize=9,labelcolor=MUTE)
        for s in panel.spines.values(): s.set_visible(False)
    left.barh([y-.15 for y in ys],[r['precision'] for r in rows],height=.26,color=TEAL,label='Precisão')
    left.barh([y+.15 for y in ys],[r['recall'] for r in rows],height=.26,color=BLUE,label='Recall')
    left.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.0%}'))
    left.set_xlim(0, max(.05, max(max(r['precision'],r['recall']) for r in rows)*1.15))
    right.barh(ys,[r['fp_cost'] for r in rows],color=RUST,height=.43,label='Alarmes falsos')
    right.barh(ys,[r['fn_cost'] for r in rows],left=[r['fp_cost'] for r in rows],color=BLUE,height=.43,label='Fraudes perdidas')
    right.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v/1000:.0f} mil' if v else '0'))
    for panel in [left,right]:
        panel.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,frameon=False,fontsize=9,handlelength=1.15,columnspacing=.9)
    render(f,'03-resultados.png')
