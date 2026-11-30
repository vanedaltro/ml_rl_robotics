"""Ajuste completo, LoRA e replay em um Transformer causal de brinquedo."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics

import torch
from torch import nn
from torch.nn import functional as F

VOC, CTX, SEP = 11, 6, 10
VARIANTES = ("base", "full", "lora", "lora_replay")


def divisao(seed=2026):
    """Numera todas as tuplas de quatro dígitos, sem duplicatas."""
    rng = torch.Generator().manual_seed(seed)
    p = torch.randperm(10_000, generator=rng)
    digits = (p[:,None] // torch.tensor([1000,100,10,1])) % 10
    return digits[:8000], digits[8000:9000], digits[9000:]


def exemplo(d, tarefa):
    """Formato: [instrução, a, b, c, d, SEP]; próximo token é a ou d."""
    if tarefa not in (0,1):
        raise ValueError("A tarefa deve ser 0 ou 1.")
    t = torch.full((len(d),1),tarefa,dtype=torch.long)
    s = torch.full((len(d),1),SEP,dtype=torch.long)
    return torch.cat((t,d,s),dim=1), d[:,0 if tarefa==0 else 3]


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if rank <= 0:
            raise ValueError("Rank deve ser positivo.")
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank,base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features,rank))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.escala = alpha/rank
        self.ativa = True

    def forward(self,x):
        y = self.base(x)
        if not self.ativa:
            return y
        return y + self.escala*F.linear(F.linear(x,self.A),self.B)


class Bloco(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d),nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d,d,bias=False) for _ in range(4))
        self.ff = nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))

    def forward(self,x):
        b,t,d = x.shape
        h = self.norm1(x)
        q,k,v = (p(h).reshape(b,t,self.heads,d//self.heads).transpose(1,2)
                 for p in (self.q,self.k,self.v))
        z = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.o(z.transpose(1,2).reshape(b,t,d))
        return x + self.ff(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self,d=32,heads=4,blocos=2):
        super().__init__()
        self.emb=nn.Embedding(VOC,d)
        self.pos=nn.Embedding(CTX,d)
        self.blocos=nn.Sequential(*(Bloco(d,heads) for _ in range(blocos)))
        self.norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,VOC,bias=False)

    def forward(self,x):
        z=self.emb(x)+self.pos(torch.arange(x.shape[1],device=x.device))
        return self.head(self.norm(self.blocos(z)))

    def adaptadores(self):
        return [m for m in self.modules() if isinstance(m,LoRA)]

    def ativar(self,estado):
        for a in self.adaptadores():
            a.ativa=estado


def adaptar(base,rank,alpha):
    m=copy.deepcopy(base).requires_grad_(False)
    for b in m.blocos:
        b.q,b.v=LoRA(b.q,rank,alpha),LoRA(b.v,rank,alpha)
    return m


def estado_base(m):
    """Normaliza chaves dos tensores base sem incluir as matrizes de LoRA."""
    out={}
    for n,p in m.named_parameters():
        if n.endswith((".A",".B")):
            continue
        out[n.replace(".base.",".")]=p.detach()
    return out


def iguais(m,n):
    a,b=estado_base(m),estado_base(n)
    return a.keys()==b.keys() and all(torch.equal(v,b[k]) for k,v in a.items())


def hash_base(m):
    h=hashlib.sha256()
    for n,p in sorted(estado_base(m).items()):
        h.update(n.encode())
        h.update(p.contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def medir(m,d):
    m.eval()
    r={}
    for tarefa,nome in ((0,"antiga"),(1,"nova")):
        acertos=0
        soma_loss=0.
        for x in d.split(128):
            prompt, y=exemplo(x,tarefa)
            z=m(prompt)[:,-1,:]
            soma_loss+=F.cross_entropy(z,y,reduction="sum").item()
            acertos+=int((z.argmax(-1)==y).sum())
        r[nome]=dict(acertos=acertos,total=len(d),exact_match=acertos/len(d),
                      loss_media=soma_loss/len(d))
    return r


def treinar(m, dados, indices_novos, lr, tarefa, indices_replay=None):
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=lr,
                          weight_decay=0.)
    m.train()
    for i,indices in enumerate(indices_novos):
        x,y=exemplo(dados[indices],tarefa)
        if indices_replay is not None:
            xr,yr=exemplo(dados[indices_replay[i]],0)
            x,y=torch.cat((x,xr)),torch.cat((y,yr))
        opt.zero_grad(set_to_none=True)
        z=m(x)[:,-1,:]
        loss=F.cross_entropy(z,y)
        loss.backward()
        opt.step()


@torch.no_grad()
def logits_off_audit(m,base,teste):
    m.eval()
    base.eval()
    for t in (0,1):
        for d in teste.split(128):
            x,_=exemplo(d,t)
            if not torch.equal(m(x),base(x)):
                return False
    return True


def execucao(s,args,treino,val,teste):
    torch.manual_seed(s)
    m=Decoder(args.largura,args.heads,args.blocos)
    rng=torch.Generator().manual_seed(10000+s)
    velho=torch.randint(len(treino),(args.base_passos,args.batch),generator=rng)
    treinar(m,treino,velho,args.base_lr,0)
    base_hash=hash_base(m)
    base_total=sum(p.numel() for p in m.parameters())
    base=dict(modo="base",passos=args.base_passos,base_hash=base_hash,
              parametros_treinaveis=base_total,parametros_totais=base_total,
              exemplos_novos=0,exemplos_antigos=velho.numel(),
              validacao=medir(m,val),teste=medir(m,teste))
    if base["validacao"]["antiga"]["exact_match"] < .95 and not args.smoke:
        raise RuntimeError("A tarefa antiga não foi aprendida: compare acima de 95%.")
    rng_nova=torch.Generator().manual_seed(20000+s)
    rng_replay=torch.Generator().manual_seed(30000+s)
    novos=torch.randint(len(treino),(args.ft_passos,args.batch),generator=rng_nova)
    replay=torch.randint(len(treino),(args.ft_passos,args.replay_batch),generator=rng_replay)
    runs=[base]
    for variante in VARIANTES[1:]:
        if variante=="full":
            f=copy.deepcopy(m)
        else:
            torch.manual_seed(40000+s)
            f=adaptar(m,args.rank,args.alpha)
        trainable=sum(p.numel() for p in f.parameters() if p.requires_grad)
        total=sum(p.numel() for p in f.parameters())
        old=replay if variante=="lora_replay" else None
        treinar(f,treino,novos,args.ft_lr,1,old)
        runs.append(dict(modo=variante,passos=args.ft_passos,
                         base_hash=hash_base(f),pesos_base_iguais=iguais(m,f),
                         parametros_treinaveis=trainable,parametros_totais=total,
                         exemplos_novos=novos.numel(),exemplos_antigos=old.numel() if old is not None else 0,
                         validacao=medir(f,val),teste=medir(f,teste)))
        if variante.startswith("lora"):
            f.ativar(False)
            runs.append(dict(modo=variante+"_off",passos=args.ft_passos,
                             base_hash=hash_base(f),pesos_base_iguais=iguais(m,f),
                             parametros_treinaveis=trainable,parametros_totais=total,
                             exemplos_novos=novos.numel(),exemplos_antigos=old.numel() if old is not None else 0,
                             logits_off_iguais_bit_a_bit=logits_off_audit(f,m,teste),
                             validacao=medir(f,val),teste=medir(f,teste)))
    for r in runs:
        r["seed"]=s
        r["esquecimento_pp"]=100*(base["teste"]["antiga"]["exact_match"]-r["teste"]["antiga"]["exact_match"])
    return runs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--saida",type=Path,default=Path("resultados.json"))
    p.add_argument("--seeds",type=int,nargs="+",default=[11,23,37])
    p.add_argument("--base-passos",type=int,default=250)
    p.add_argument("--ft-passos",type=int,default=180)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--replay-batch",type=int,default=16)
    p.add_argument("--rank",type=int,default=4)
    p.add_argument("--alpha",type=float,default=8)
    p.add_argument("--base-lr",type=float,default=.003)
    p.add_argument("--ft-lr",type=float,default=.003)
    p.add_argument("--largura",type=int,default=32)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--blocos",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--smoke",action="store_true",help="dispensa o portão de 95% da tarefa antiga")
    a=p.parse_args()
    if min(a.base_passos,a.ft_passos,a.batch,a.replay_batch,a.rank,
           a.largura,a.heads,a.blocos,a.threads)<1 or a.largura%a.heads:
        p.error("use dimensões positivas, largura divisível por heads")
    torch.set_num_threads(a.threads)
    sets=divisao()
    runs=[]
    for s in a.seeds:
        new=execucao(s,a,*sets)
        runs.extend(new)
        for x in new:
            old,n=x["teste"]["antiga"]["exact_match"],x["teste"]["nova"]["exact_match"]
            print(f'{s:3} {x["modo"]:16} antiga={old:.3f} nova={n:.3f}',flush=True)
    resumo={}
    for modo in dict.fromkeys(x["modo"] for x in runs):
        rs=[x for x in runs if x["modo"]==modo]
        def ms(values):
            v=list(values)
            return {"media":statistics.mean(v),"dp_amostral":statistics.stdev(v) if len(v)>1 else None}
        resumo[modo]={"antiga":ms(r["teste"]["antiga"]["exact_match"] for r in rs),
                      "nova":ms(r["teste"]["nova"]["exact_match"] for r in rs),
                      "esquecimento_pp":ms(r["esquecimento_pp"] for r in rs)}
    output=dict(config={k:v for k,v in vars(a).items() if k!="saida"},
                split_tuplas=[len(s) for s in sets],split_seed=2026,
                versoes={"torch":str(torch.__version__),"python":platform.python_version(),
                         "cpu":platform.machine()},
                execucoes=runs,resumo=resumo)
    a.saida.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
