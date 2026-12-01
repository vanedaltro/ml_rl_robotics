"""NVIDIA Warp: AXPY e lote de massas-molas amortecidas em CPU/CUDA."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time

import numpy as np
import warp as wp


@wp.kernel
def axpy(a: float, x: wp.array(dtype=wp.float32),
         y: wp.array(dtype=wp.float32), z: wp.array(dtype=wp.float32)):
    i = wp.tid()
    z[i] = a * x[i] + y[i]


@wp.kernel
def passo(x: wp.array(dtype=wp.float32), v: wp.array(dtype=wp.float32),
          m: wp.array(dtype=wp.float32), k: wp.array(dtype=wp.float32),
          c: wp.array(dtype=wp.float32), dt: float):
    i = wp.tid()
    # Mundo i só lê e escreve sua própria posição e velocidade.
    aceleracao = (-k[i] * x[i] - c[i] * v[i]) / m[i]
    v_nova = v[i] + dt * aceleracao
    v[i] = v_nova
    x[i] = x[i] + dt * v_nova


def inicializar():
    # Permite override para manter o cache do aluno entre execuções.
    cache = os.environ.get("WARP_CACHE_PATH", str(Path(tempfile.gettempdir())/"warp-tutorial-cache"))
    wp.config.kernel_cache_dir = cache
    wp.config.log_level = wp.LOG_ERROR
    wp.init()


def parametros(n, seed=42):
    rng = np.random.default_rng(seed)
    draw = lambda a,b: rng.uniform(a,b,n).astype(np.float32)
    return (draw(-1,1), draw(-.5,.5), draw(.8,1.5), draw(2,6), draw(.15,.65))


def vetores(device):
    x=np.array([1,2,3,4],dtype=np.float32)
    y=np.array([10,20,30,40],dtype=np.float32)
    a=wp.array(x,dtype=wp.float32,device=device)
    b=wp.array(y,dtype=wp.float32,device=device)
    z=wp.empty(len(x),dtype=wp.float32,device=device)
    wp.launch(axpy,dim=len(x),inputs=[2.,a,b,z],device=device)
    wp.synchronize_device(device)
    return z.numpy()


def buffers(estado,device):
    return [wp.array(a,dtype=wp.float32,device=device) for a in estado]


def lancar(arrays,n,steps,dt,device):
    for _ in range(steps):
        wp.launch(passo,dim=n,inputs=[*arrays,dt],device=device)


def simular(estado,steps,dt,device="cpu",amostrar=0):
    arrays = buffers(estado,device)
    n = len(estado[0])
    if amostrar > 0:
        trace=[dict(passo=0,t=0.,x=float(estado[0][0]),v=float(estado[1][0]))]
        for i in range(1,steps+1):
            lancar(arrays,n,1,dt,device)
            if i % amostrar == 0 or i == steps:
                wp.synchronize_device(device)
                trace.append(dict(passo=i,t=i*dt,x=float(arrays[0].numpy()[0]),
                                  v=float(arrays[1].numpy()[0])))
    else:
        trace=[]
        lancar(arrays,n,steps,dt,device)
    wp.synchronize_device(device)
    return arrays[0].numpy(), arrays[1].numpy(), trace


def numpy_discreto(estado,steps,dt):
    x,v,m,k,c=[a.astype(np.float64) for a in estado]
    for _ in range(steps):
        v += dt * ((-k * x - c * v) / m)
        x += dt * v
    return x,v


def analitica(estado,t):
    x0,v0,m,k,c=[p.astype(np.float64) for p in estado]
    a=c/(2*m)
    w2=k/m-a*a
    if np.any(w2<=0):
        raise ValueError("Referência fechada implementada somente para subamortecimento.")
    w=np.sqrt(w2)
    A,B=x0,(v0+a*x0)/w
    e,C,S=np.exp(-a*t),np.cos(w*t),np.sin(w*t)
    return e*(A*C+B*S),e*((-a*A+w*B)*C+(-a*B-w*A)*S)


def erro(real,ref):
    return dict(posicao_max_m=float(np.max(np.abs(real[0]-ref[0]))),
                velocidade_max_m_s=float(np.max(np.abs(real[1]-ref[1]))))


def nome_cpu():
    try:
        for linha in Path("/proc/cpuinfo").read_text().splitlines():
            if linha.startswith("model name"):
                return linha.split(":",1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def benchmark(estado,steps,dt,device,rep):
    n=len(estado[0])
    # Uma simulação reserva seus buffers e compila fora da janela medida.
    warm=buffers(estado,device)
    lancar(warm,n, min(20,steps),dt,device)
    wp.synchronize_device(device)
    tem=[]
    for _ in range(rep):
        arr=buffers(estado,device)
        wp.synchronize_device(device)
        t0=time.perf_counter()
        lancar(arr,n,steps,dt,device)
        wp.synchronize_device(device)
        tem.append(time.perf_counter()-t0)
    med=statistics.median(tem)
    return dict(repeticoes=rep, segundos=tem, mediana_s=med,
                passos_de_mundo_por_segundo=n*steps/med,
                inclui="loop Python, lançamentos Warp, execução e sincronização final",
                exclui="JIT/aquecimento, alocação, upload inicial e download final")


def relatorio(a):
    inicializar()
    cuda=wp.is_cuda_available()
    if a.device.startswith("cuda") and not cuda:
        raise ValueError("CUDA solicitado, mas nenhum dispositivo CUDA foi encontrado.")
    if a.verificar_cuda and not cuda:
        raise ValueError("Paridade CUDA solicitada, mas nenhum dispositivo CUDA foi encontrado.")
    dev=wp.get_device(a.device)
    estado=parametros(a.mundos,a.seed)
    z=vetores(dev)
    np.testing.assert_array_equal(z,[12,24,36,48])
    xp,vp,trace=simular(estado,a.passos,a.dt,dev,max(1,a.passos//40))
    ref_d=numpy_discreto(estado,a.passos,a.dt)
    ref_c=analitica(estado,a.passos*a.dt)
    estados=(xp,vp)
    erros_d=erro(estados,ref_d)
    erros_c=erro(estados,ref_c)
    if not math.isfinite(max(erros_d.values())):
        raise ValueError("Simulação divergiu; reduza --dt ou --passos.")
    np.testing.assert_allclose(xp,ref_d[0],atol=4e-5,rtol=5e-5)
    np.testing.assert_allclose(vp,ref_d[1],atol=4e-5,rtol=5e-5)
    for p in trace:
        x,v=analitica(estado,p["t"])
        p.update(x_analitico=float(x[0]),v_analitica=float(v[0]))
    p_ref=[]
    for factor in (1,2,4):
        x,v,_=simular(estado,a.passos*factor,a.dt/factor,dev)
        p_ref.append(dict(dt=a.dt/factor,**erro((x,v),ref_c)))
    r=dict(warp=wp.__version__,python=platform.python_version(),numpy=np.__version__,
           platform=platform.platform(),cpu=nome_cpu(),device=str(dev),
           device_name=dev.name,cuda_disponivel=cuda,seed=a.seed,mundos=a.mundos,
           dt_s=a.dt,passos=a.passos,horizonte_fisico_s=a.passos*a.dt,
           axpy=z.tolist(),erro_vs_numpy_discreto=erros_d,
           erro_vs_solucao_analitica=erros_c,refino=p_ref,trajetoria_mundo_0=trace)
    if a.benchmark:
        r["benchmark"]=benchmark(estado,a.passos,a.dt,dev,a.benchmark)
    if a.verificar_cuda:
        xc,vc,_=simular(estado,a.passos,a.dt,"cpu")
        xg,vg,_=simular(estado,a.passos,a.dt,"cuda:0")
        np.testing.assert_allclose(xc,xg,atol=4e-5,rtol=5e-5)
        np.testing.assert_allclose(vc,vg,atol=4e-5,rtol=5e-5)
        r["paridade_cuda"] = dict(device=wp.get_device("cuda:0").name,
                                  **erro((xg,vg),(xc,vc)))
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--mundos",type=int,default=2048)
    p.add_argument("--passos",type=int,default=400)
    p.add_argument("--dt",type=float,default=.005)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--benchmark",type=int,default=0,metavar="REP")
    p.add_argument("--verificar-cuda",action="store_true")
    p.add_argument("--saida",type=Path)
    a=p.parse_args()
    if a.mundos<1 or a.passos<1 or not math.isfinite(a.dt) or not 0<a.dt<=.1 or a.benchmark<0:
        p.error("mundos/passos positivos, 0 < dt ≤ 0,1 e benchmark não negativo.")
    try:
        r=relatorio(a)
    except (ValueError, AssertionError) as exc:
        p.error(str(exc))
    saida=json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if a.saida:
        a.saida.write_text(saida,encoding="utf-8")
        print(f'Gravado: {a.saida}; {r["mundos"]} mundos em {r["device"]}')
    else:
        print(saida,end="")


if __name__=="__main__":
    main()
