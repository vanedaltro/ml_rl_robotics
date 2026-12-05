"""Atenção completa, janela e top-k no mini Transformer da trilha."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

# Reutiliza o modelo e o gerador do capítulo anterior, sem alterar seu código.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rope-yarn"))
from rope_yarn import Rotary, batch, fit, rotate  # noqa: E402


class Decode(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    hidden: torch.Tensor
    last: torch.Tensor
    scale: float


def prepare(model, ids, values, config):
    """Extrai Q final e K/V do prefixo. Válido aqui porque há um só bloco."""
    b, t = ids.shape
    x = model.key(ids) + model.val(values)
    h = model.norm1(x)
    q, k, v = model.qkv(h).reshape(b,t,3,model.heads,model.dim).permute(2,0,3,1,4)
    pos = torch.arange(t,device=ids.device)
    q = rotate(q[:, :, -1:],pos[-1:],config)
    k = rotate(k,pos,config)
    return Decode(q,k,v,h,x[:,-1:],config.score_scale / math.sqrt(model.dim))


def scores(q,k,scale):
    return (q @ k.transpose(-1,-2)) * scale


def core(q,k,v,scale,mask=None):
    z = scores(q,k,scale)
    if mask is not None:
        z = z.masked_fill(~mask, float("-inf"))
    return z.softmax(dim=-1) @ v


def gather(x, indices):
    """x [B,H,T,D]; indices [B,K], compartilhados por todas as cabeças."""
    return x.gather(2,indices[:,None,:,None].expand(-1,x.size(1),-1,x.size(3)))


def topk_indices(qi,ki,k):
    if not 1 <= k <= ki.size(1):
        raise ValueError("k deve estar entre 1 e o número de posições válidas")
    return index_logits(qi,ki).topk(k,dim=-1,sorted=False).indices


def index_logits(qi,ki):
    return (ki @ qi.unsqueeze(-1)).squeeze(-1)


def sparse_core(q,k,v,scale,indices):
    return core(q,gather(k,indices),gather(v,indices),scale)


def masked_core(q,k,v,scale,indices):
    mask = torch.zeros(k.size(0),k.size(2),dtype=torch.bool,device=k.device)
    mask.scatter_(1,indices,True)
    return core(q,k,v,scale,mask[:,None,None,:])


class TinyIndexer(nn.Module):
    """Um par de projeções pequenas; não replica Lightning Indexer."""
    def __init__(self,width=32, index_dim=4):
        super().__init__()
        self.q = nn.Linear(width,index_dim,bias=False)
        self.k = nn.Linear(width,index_dim,bias=False)

    def project(self,h):
        return self.q(h[:,-1]), self.k(h)


def fit_indexer(model,seed,steps):
    torch.manual_seed(seed+4121)
    index = TinyIndexer(model.width)
    optim = torch.optim.AdamW(index.parameters(),lr=.01)
    g = torch.Generator().manual_seed(seed+71072)
    for i in range(steps):
        x,v,_ = batch(g,64,32)
        with torch.no_grad():
            d = prepare(model,x,v,Rotary())
            teacher = scores(d.q,d.k,d.scale).softmax(dim=-1).mean(dim=1).squeeze(1)
        qi,ki = index.project(d.hidden)
        loss = F.kl_div(index_logits(qi,ki).log_softmax(-1),teacher,reduction="batchmean")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    return index.eval()


def finish(model,d,output):
    h=d.last+model.proj(output.transpose(1,2).reshape(d.last.size(0),1,model.width))
    return model.head(model.norm3(h+model.ff(model.norm2(h))))[:,0]


@torch.inference_mode()
def quality(model,index,examples,k=16,window=16):
    results=[]
    c=Rotary("yarn",4)
    parity_error=0.0
    dense_error=0.0
    for (length,distance),(x,values,y) in examples.items():
        d=prepare(model,x,values,c)
        qi,ki=index.project(d.hidden)
        b=x.size(0)
        bound=min(window,length)
        shortlist=topk_indices(qi,ki,min(k,length))
        target=length-1-distance
        options={
            "full": (core(d.q,d.k,d.v,d.scale), torch.ones(b,dtype=torch.bool), length),
            "local": (core(d.q,d.k[:,:,-bound:],d.v[:,:,-bound:],d.scale),
                      torch.full((b,),target>=length-bound), bound),
            "topk_gather":(sparse_core(d.q,d.k,d.v,d.scale,shortlist),
                           (shortlist==target).any(-1),shortlist.size(1)),
            "topk_masked":(masked_core(d.q,d.k,d.v,d.scale,shortlist),
                           (shortlist==target).any(-1),shortlist.size(1)),
        }
        if length == 32:
            full_logits = finish(model,d,options["full"][0])[:8]
            reference = model(x[:8],values[:8],c)[:,-1]
            dense_error=max(dense_error,float((full_logits-reference).abs().max()))
        parity_error=max(parity_error,float((options["topk_gather"][0]-options["topk_masked"][0]).abs().max()))
        for method,(output,seen,count) in options.items():
            hit=finish(model,d,output).argmax(-1)==y
            results.append(dict(length=length,distance=distance,method=method,n=b,
                                hits=int(hit.sum()),visible=int(seen.sum()),
                                hits_visible=int((hit & seen).sum()),keys_kept=count,
                                score_width=length if method in ("full","topk_masked") else count))
    if max(parity_error,dense_error)>2e-5:
        raise AssertionError(f"paridade incorreta: {parity_error}, {dense_error}")
    return results,parity_error,dense_error


@torch.inference_mode()
def benchmark(lengths=(128,1024,4096,16384),k=16,samples=91,repeats=30):
    """Só decode da última consulta, com Q/K/V e índice Q/K já projetados."""
    g=torch.Generator().manual_seed(29461)
    out={}
    for t in lengths:
        q=torch.randn(1,4,1,8,generator=g)
        key,val=[torch.randn(1,4,t,8,generator=g) for _ in range(2)]
        qi=torch.randn(1,4,generator=g)
        # Layout contíguo de cache do indexador: [B,T,4].
        ki=torch.randn(1,t,4,generator=g)
        sc=8 ** -.5
        limit=min(k,t)
        shortlist=topk_indices(qi,ki,limit)
        gathered_k,gathered_v=gather(key,shortlist),gather(val,shortlist)
        raw=index_logits(qi,ki)
        funcs={
            "dense":lambda: core(q,key,val,sc),
            "local":lambda: core(q,key[:,:,-limit:],val[:,:,-limit:],sc),
            "index_scores":lambda: index_logits(qi,ki),
            "topk_only":lambda: raw.topk(limit,dim=-1,sorted=False).indices,
            "selector_inclusive":lambda: topk_indices(qi,ki,limit),
            "gather_only":lambda: (gather(key,shortlist),gather(val,shortlist)),
            "main_k_only":lambda: core(q,gathered_k,gathered_v,sc),
            "masked_total":lambda: masked_core(q,key,val,sc,topk_indices(qi,ki,limit)),
            "gather_total":lambda: sparse_core(q,key,val,sc,topk_indices(qi,ki,limit)),
        }
        observations=defaultdict(list)
        for f in funcs.values():
            for _ in range(10): f()
        order=list(funcs)
        for i in range(samples):
            shift=i%len(order)
            for name in order[shift:]+order[:shift]:
                f=funcs[name]
                start=time.perf_counter_ns()
                for _ in range(repeats): f()
                observations[name].append((time.perf_counter_ns()-start)/repeats/1e3)
        out[t]={n:dict(p50_us=statistics.median(v),
                       p95_us=sorted(v)[math.ceil(.95*len(v))-1]) for n,v in observations.items()}
    return dict(samples=samples,repeats=repeats,dtype="float32",batch=1,heads=4,head_dim=8,
                index_dim=4,k=k,by_length=out)


def measure(steps=800,index_steps=220,n=256,k=16,seeds=(7,13,23),samples=91,repeats=30):
    grid={32:(4,24),64:(4,48),128:(4,28,60,92,120)}
    rng=torch.Generator().manual_seed(82011)
    examples={}
    for dist in sorted({d for ds in grid.values() for d in ds}):
        x,v,y=batch(rng,n,128,dist)
        for length,ds in grid.items():
            if dist in ds: examples[length,dist]=(x[:,-length:],v[:,-length:],y)
    runs=[]
    for seed in seeds:
        model,_=fit(seed,steps)
        index=fit_indexer(model,seed,index_steps)
        results,p,d=quality(model,index,examples,k=k,window=k)
        runs.append(dict(seed=seed,cells=results,mask_gather_max_error=p,full_ref_max_error=d))
        print(f"seed {seed}: paridade mask/gather {p:.3g}",flush=True)
    return dict(torch=torch.__version__,platform=platform.machine(),
                threads=torch.get_num_threads(),steps=steps,index_steps=index_steps,
                n_per_cell=n,k=k,grid=grid,runs=runs,benchmark=benchmark(k=k,samples=samples,repeats=repeats))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--index-steps",type=int,default=220)
    p.add_argument("--n",type=int,default=256)
    p.add_argument("--k",type=int,default=16)
    p.add_argument("--seeds",type=int,nargs="+",default=[7,13,23])
    p.add_argument("--samples",type=int,default=91)
    p.add_argument("--repeats",type=int,default=30)
    p.add_argument("--out",type=Path,default=Path("resultados.json"))
    a=p.parse_args()
    if min(a.steps,a.index_steps,a.n,a.k,a.samples,a.repeats)<1: p.error("use valores positivos")
    torch.set_num_threads(1)
    results=measure(a.steps,a.index_steps,a.n,a.k,tuple(a.seeds),a.samples,a.repeats)
    a.out.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")
