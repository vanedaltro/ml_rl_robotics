"""Decoder de caracteres: float, STE e trits diretos com atualização discreta."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

VARIANTES = ("float", "ste", "direto")
SHA_TINY = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def absmean(w):
    escala = w.abs().mean().clamp_min(1e-5)
    return (w / escala).round().clamp(-1, 1), escala


def ste(x, discreto):
    # Primeiro termo sem gradiente preserva exatamente o valor discreto.
    return discreto.detach() + (x - x.detach())


def ativacao8(x):
    escala = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127
    return ste(x, (x / escala).round().clamp(-127, 127) * escala)


def empacotar(q):
    cod = (q.reshape(-1).to(torch.int8) + 1).to(torch.uint8)
    cod = F.pad(cod, (0, (-cod.numel()) % 4), value=1).reshape(-1, 4)
    return cod[:, 0] | (cod[:, 1] << 2) | (cod[:, 2] << 4) | (cod[:, 3] << 6)


def desempacotar(p, forma):
    cod = torch.stack([(p >> shift) & 3 for shift in (0, 2, 4, 6)], -1).flatten()
    return (cod[:math.prod(forma)].to(torch.int8) - 1).reshape(forma)


class Projecao(nn.Module):
    """Sem bias. Escala escalar por matriz; nenhuma ativação permanece int8."""
    def __init__(self, entrada, saida, variante, a8=False):
        super().__init__()
        self.variante, self.forma = variante, (saida, entrada)
        self.a8 = a8
        w = torch.empty(self.forma).uniform_(-entrada**-0.5, entrada**-0.5)
        self.trit_temporario = None
        if variante == "direto":
            q, s = absmean(w)
            self.log_escala = nn.Parameter(s.log())
            self.register_buffer("packed", empacotar(q))
            self.register_buffer("momento_bf16", torch.zeros_like(w, dtype=torch.bfloat16),
                                 persistent=False)
        else:
            self.peso = nn.Parameter(w)

    def trits(self):
        return (desempacotar(self.packed, self.forma) if self.variante == "direto"
                else absmean(self.peso.detach())[0])

    def forward(self, x):
        if self.variante == "float":
            return F.linear(x, self.peso)
        if self.a8:
            x = ativacao8(x)
        if self.variante == "ste":
            trits, escala = absmean(self.peso.detach())
            return F.linear(x, ste(self.peso, trits * escala))
        q = self.trits().float()
        if torch.is_grad_enabled():
            if self.trit_temporario is not None:
                raise RuntimeError("A variante direta requer um passo por forward de treino.")
            self.trit_temporario = q.requires_grad_()
        return F.linear(x, self.log_escala.exp() * q)

    @torch.no_grad()
    def trocar(self, beta, tau_in, tau_out):
        if self.variante != "direto" or self.trit_temporario is None:
            raise RuntimeError("Operação requer backward direto.")
        q = self.trit_temporario
        # dL/dq = escala * dL/dW_efetivo
        g = q.grad / self.log_escala.exp().clamp_min(1e-5)
        m = self.momento_bf16.float().mul_(beta).add_(g, alpha=-(1-beta))
        self.momento_bf16.copy_(m)
        m = self.momento_bf16.float()
        rms = m.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        vai_zero = ((q > 0) & (m < -tau_in*rms)) | ((q < 0) & (m > tau_in*rms))
        vai_mais = (q == 0) & (m > tau_out*rms)
        vai_menos = (q == 0) & (m < -tau_out*rms)
        novo = torch.where(vai_menos, -1, torch.where(vai_mais, 1,
                           torch.where(vai_zero, 0, q)))
        self.packed.copy_(empacotar(novo))
        trocado = vai_zero | vai_mais | vai_menos
        self.momento_bf16[trocado] = 0
        self.trit_temporario = None
        return int(trocado.sum())


class Bloco(nn.Module):
    def __init__(self, d, heads, modo, a8=False):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = Projecao(d, 3*d, modo, a8), Projecao(d, d, modo, a8)
        self.up, self.down = Projecao(d, 2*d, modo, a8), Projecao(2*d, d, modo, a8)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (u.reshape(b,t,self.heads,d//self.heads).transpose(1,2)
                   for u in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1,2).reshape(b,t,d))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Decoder(nn.Module):
    def __init__(self, voc, t, d, heads, blocos, modo, a8=False):
        super().__init__()
        self.emb = nn.Embedding(voc,d)
        self.pos = nn.Embedding(t,d)
        self.blocos = nn.Sequential(*(Bloco(d,heads,modo,a8) for _ in range(blocos)))
        self.norm = nn.LayerNorm(d)
        # Head linear amarrado ao embedding; ambos FP32.
        self.projecoes = [p for p in self.modules() if isinstance(p, Projecao)]

    def forward(self, x):
        t = x.shape[1]
        a = self.emb(x) + self.pos(torch.arange(t,device=x.device))
        return F.linear(self.norm(self.blocos(a)), self.emb.weight)


def dados(caminho):
    raw = Path(caminho).read_bytes()
    texto = raw.decode("utf-8")
    a, b = int(.8*len(texto)), int(.9*len(texto))
    # Vocabulário ajustado no treino, não na validação/teste.
    letras = sorted(set(texto[:a]))
    ids = {ch:i for i,ch in enumerate(letras)}
    x = torch.tensor([ids.get(c,len(ids)) for c in texto])
    return (x[:a],x[a:b],x[b:]), len(ids)+1, hashlib.sha256(raw).hexdigest()


def batch(data, starts, context):
    intervalos = starts[:,None] + torch.arange(context)[None,:]
    return data[intervalos], data[intervalos+1]


@torch.no_grad()
def avaliar(modelo, dados, starts, a):
    modelo.eval()
    soma, cont = 0., 0
    for s in starts.split(a.batch):
        x, y = batch(dados, s, a.contexto)
        z = modelo(x)
        soma += F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="sum").item()
        cont += y.numel()
    modelo.train()
    loss = soma/cont
    return dict(nll=loss, perplexidade=math.exp(loss), bits_por_caractere=loss/math.log(2),
                caracteres_alvo=cont)


def rodar(partes,voc,seed,modo,a):
    treino,val,test = partes
    torch.manual_seed(seed)
    model = Decoder(voc,a.contexto,a.largura,a.heads,a.blocos,modo,a.a8)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.0)
    ntrits = sum(math.prod(p.forma) for p in model.projecoes)
    params_equiv = sum(p.numel() for p in model.parameters() if p.ndim > 0)+(
        ntrits if modo=="direto" else 0)
    emp_bytes = sum(p.packed.numel() for p in model.projecoes) if modo=="direto" else 0
    rand = torch.Generator().manual_seed(52000+seed)
    tr = torch.randint(len(treino)-a.contexto,(a.passos,a.batch),generator=rand)
    val_starts = torch.arange(0,min(len(val)-a.contexto,a.janelas_eval*a.contexto),a.contexto)
    test_starts = torch.arange(0,min(len(test)-a.contexto,a.janelas_eval*a.contexto),a.contexto)
    history=[]
    dx=[]
    start=time.perf_counter()
    for i,s in enumerate(tr,1):
        x,y = batch(treino,s,a.contexto)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0,1), y.flatten())
        loss.backward()
        if modo=="direto":
            beta = 1 - .01 * 10 ** (-float(i-1)/max(1,a.passos))
            dx.append(sum(p.trocar(beta,a.tau_in,a.tau_out) for p in model.projecoes)/ntrits)
        opt.step()
        if i in {1,a.passos//4,a.passos//2,a.passos*3//4,a.passos}:
            history.append(dict(passo=i,**avaliar(model,val,val_starts,a)))
    teste = avaliar(model,test,test_starts,a)
    histograma = None
    delta_final = None
    if modo != "float":
        hist = [0,0,0]
        for p in model.projecoes:
            qq = p.trits()
            for i,v in enumerate((-1,0,1)):
                hist[i] += int((qq==v).sum())
        histograma=dict(zip(("-1","0","+1"),hist))
        # Recria a inicialização apenas para a telemetria final: sem manter
        # cópia de cada trit (nem peso float latente) durante o treino.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            inicial = Decoder(voc,a.contexto,a.largura,a.heads,a.blocos,modo,a.a8)
        delta_final = sum(int((p.trits() != q.trits()).sum())
                          for p,q in zip(model.projecoes,inicial.projecoes))
    return dict(seed=seed,variante=modo,params_equivalentes_sem_escalas=params_equiv,
                pesos_corpo=ntrits,modelo_packed_corpo_bytes=emp_bytes,
                momento_corpo_bytes=2*ntrits if modo=="direto" else None,
                ultimos_10_flip_medio=statistics.mean(dx[-10:]) if dx else None,
                total_eventos_flip=round(sum(dx)*ntrits) if dx else None,
                trits_diferentes_do_inicio=delta_final,
                histograma_trits=histograma, ultimo_treino_nll=loss.item(), validacao=history,
                teste=teste, duracao_s=time.perf_counter()-start,
                tokens_treino=a.passos*a.batch*a.contexto)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dados",type=Path,required=True)
    p.add_argument("--saida",type=Path,default=Path("resultados.json"))
    p.add_argument("--passos",type=int,default=400)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--contexto",type=int,default=64)
    p.add_argument("--largura",type=int,default=48)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--blocos",type=int,default=2)
    p.add_argument("--janelas-eval",type=int,default=96)
    p.add_argument("--seeds",nargs="+",type=int,default=[11,23,37])
    p.add_argument("--variantes",nargs="+",choices=VARIANTES,default=list(VARIANTES))
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--tau-in",type=float,default=2.0)
    p.add_argument("--tau-out",type=float,default=2.75)
    p.add_argument("--a8",action="store_true",help="Quantiza entradas das projeções ternárias (ablação opcional, não usada nos resultados principais).")
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if min(a.passos,a.batch,a.contexto,a.largura,a.heads,a.blocos,a.janelas_eval,a.threads) <= 0 or a.largura%a.heads:
        p.error("Dimensões, passos e threads devem ser positivos; largura múltipla de heads.")
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(torch.float32)
    partes,voc,sha=dados(a.dados)
    if min(map(len,partes))<=a.contexto:
        p.error("Arquivo precisa permitir janelas completas em cada split.")
    config={k:v for k,v in vars(a).items() if k not in {"dados","saida"}}
    output=dict(config=config,sha256=sha, tiny_shakespeare_original=sha==SHA_TINY,
                caracteres_split=[len(d) for d in partes], vocabulario=voc,
                torch=str(torch.__version__), python=platform.python_version(),
                sistema=platform.platform(), execucoes=[])
    for seed in a.seeds:
        for modo in a.variantes:
            r=rodar(partes,voc,seed,modo,a)
            output["execucoes"].append(r)
            print(f'{seed:3} {modo:6} val={r["validacao"][-1]["nll"]:.4f} teste={r["teste"]["nll"]:.4f} ({r["duracao_s"]:.2f}s)',flush=True)
            a.saida.write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n")
    output["resumo"]={}
    for modo in a.variantes:
        v=[r["teste"]["nll"] for r in output["execucoes"] if r["variante"]==modo]
        output["resumo"][modo]=dict(media_teste_nll=statistics.mean(v),
                                    desvio_amostral_teste_nll=statistics.stdev(v) if len(v)>1 else None)
    a.saida.write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
