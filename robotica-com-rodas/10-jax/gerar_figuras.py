import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as p
import numpy as np
import jax.numpy as jnp

root=pathlib.Path(sys.argv[1])
sys.path.insert(0,str(root))
from laboratorio import oscilador
out=root/'figuras'
ink='#12243c'; muted='#526884'; teal='#087F79'; blues='#295BC4'; orange='#CE632C'
bg='#f2f6fb'
def base(n,title,subtitle):
    f,ax=plt.subplots(figsize=(12,6.27),dpi=120)
    f.patch.set_facecolor(bg)
    ax.set(xlim=(0,12),ylim=(0,6.27)); ax.axis('off'); ax.set_position([0,0,1,1])
    ax.text(.62,5.68,'ROBÓTICA COM RODAS   /   LAB 10    •    '+n,fontsize=11,color=teal,weight='bold')
    ax.text(.62,5.01,title,fontsize=32,color=ink,weight='bold')
    ax.text(.64,4.57,subtitle,fontsize=13,color=muted)
    ax.text(.63,.38,'VÂNIA DALTRO    /    MACHINE LEARNING E ROBÓTICA',fontsize=9,color=muted,weight='bold')
    return f,ax
def card(ax,x,y,w,h,title,lines,color):
    ax.add_patch(p.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.14',facecolor='white',edgecolor='#dbe5f2',linewidth=1.2))
    ax.add_patch(p.Circle((x+.26,y+h-.38),.06,color=color))
    ax.text(x+.43,y+h-.46,title,fontsize=20,color=color,weight='bold')
    ax.text(x+.26,y+h-.93,'\n'.join(lines),fontsize=12,color=ink,va='top',linespacing=1.4)
def save(f,name):
    f.savefig(out/name,facecolor=bg); plt.close(f)
f,a=base('01','JAX: uma função, três transformações','Escreva a loss uma vez. Derive, aplique em lote e compile.')
for x,t,txt,c in [(0.65,'grad',['Deriva a perda escalar','em relação aos pesos.'],teal),(4.52,'vmap',['Aplica o gradiente a','cada exemplo do lote.'],blues),(8.39,'jit',['Compila a composição','para as formas usadas.'],orange)]:
    card(a,x,2.09,2.96,1.66,t,txt,c)
for x in [3.74,7.61]:
    a.annotate('',xy=(x+.63,2.90),xytext=(x,2.90),arrowprops=dict(arrowstyle='-|>',color=muted,lw=1.7))
a.text(.68,1.32,'jit(vmap(grad(loss)))',fontsize=21,color=ink,family='monospace',weight='bold')
save(f,'01-transformacoes.png')
f,a=base('02','Da equação ao parâmetro','Posição observada → erro na trajetória → nova frequência.')
card(a,.66,1.16,3.67,2.96,'Mola ideal',['x′ = v','v′ = −ω²x','','RK4 aproxima a trajetória.','A loss mede a diferença.','O gradiente ajusta ω.'],teal)
plot=f.add_axes([.43,.20,.50,.45],facecolor='white')
ts=np.arange(161)*.025
plot.plot(ts,np.asarray(oscilador(jnp.asarray(1.2)))[:,0],color=orange,lw=2,label='RK4 · chute ω = 1,2')
plot.plot(ts,np.cos(1.7*ts),color=teal,lw=2.5,label='Observado · cos(1,7t)')
plot.set(xlabel='tempo (s)',ylabel='posição',xlim=(0,4),ylim=(-1.1,1.15)); plot.grid(alpha=.18)
plot.legend(loc='upper center',fontsize=8,ncol=2)
save(f,'02-edo.png')
f,a=base('03','Trajetórias em lote','scan percorre as colunas. vmap aplica a mesma função em todas as linhas.')
for k,(label,c) in enumerate([('Mundo A',teal),('Mundo B',blues),('Mundo C',orange)]):
    y=3.51-0.87*k
    a.text(.72,y,label,fontsize=13,color=ink,va='center',weight='bold')
    for j in range(4):
        x=2.55+1.91*j
        a.add_patch(p.FancyBboxPatch((x,y-.27),1.19,.54,boxstyle='round,pad=0.035',edgecolor=c,facecolor='white',linewidth=1.5))
        a.text(x+.595,y,f'estado {j}',fontsize=10,color=c,ha='center',va='center')
        if j<3: a.annotate('',xy=(x+1.80,y),xytext=(x+1.29,y),arrowprops=dict(arrowstyle='-|>',color=muted,lw=1.4))
a.text(2.55,.92,'Tempo → ação da política + passo de física',color=ink,fontsize=16,weight='bold')
save(f,'03-rollouts.png')
