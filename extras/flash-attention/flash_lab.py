"""Troca apenas a MHA do mini Transformer da série, durante prefill causal."""
import argparse
import importlib.util
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BASE = Path(__file__).resolve().parents[1] / "kv-cache" / "kv_cache.py"
spec = importlib.util.spec_from_file_location("kv_cache_base", BASE)
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


def dense(q, k, v):
    t = q.size(-2)
    p = torch.arange(t, device=q.device)
    scores = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -0.5)
    return scores.masked_fill(p[:, None] < p[None, :], -torch.inf).softmax(-1) @ v


def online(q, k, v, tile=64):
    """Referência de prefill causal em blocos; não é um kernel FlashAttention."""
    if tile < 1:
        raise ValueError("tile deve ser positivo")
    t = q.size(-2)
    outputs = []
    for start in range(0, t, tile):
        stop = min(start + tile, t)
        qi = q[..., start:stop, :]
        idx = torch.arange(start, stop, device=q.device)
        m = qi.new_full((*qi.shape[:-1], 1), -torch.inf)
        l = torch.zeros_like(m)
        u = qi.new_zeros((*qi.shape[:-1], v.size(-1)))
        # Nunca lemos blocos totalmente no futuro; mascara a diagonal.
        for j in range(0, stop, tile):
            end = min(j + tile, t)
            key_idx = torch.arange(j, end, device=q.device)
            s = (qi @ k[..., j:end, :].transpose(-1, -2)) * (q.size(-1) ** -0.5)
            s = s.masked_fill(idx[:, None] < key_idx[None, :], -torch.inf)
            new_m = torch.maximum(m, s.amax(-1, keepdim=True))
            old_factor = (m - new_m).exp()
            p = (s - new_m).exp()
            l = old_factor * l + p.sum(-1, keepdim=True)
            u = old_factor * u + p @ v[..., j:end, :]
            m = new_m
        outputs.append(u / l)
    return torch.cat(outputs, dim=-2)


def attention(q, k, v, mode):
    if mode == "dense":
        return dense(q, k, v)
    if mode == "online":
        return online(q, k, v)
    backend = {"math": SDPBackend.MATH, "flash": SDPBackend.FLASH_ATTENTION}[mode]
    # Backend único: indisponibilidade é erro, nunca muda para MATH sozinho.
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)


def project(a, x):
    b, t, _ = x.shape
    return tuple(p(x).reshape(b, t, a.heads, a.d).transpose(1, 2) for p in (a.q, a.k, a.v))


def logits(model, ids, mode):
    _, t = ids.shape
    h = model.tok(ids) + model.pos(torch.arange(t, device=ids.device))
    q, k, v = project(model.attn, model.norm1(h))
    y = attention(q, k, v, mode).transpose(1, 2).reshape(ids.size(0), t, -1)
    h = h + model.attn.out(y)
    return model.head(model.norm3(h + model.ff(model.norm2(h))))


def logits_error(actual, expected, rtol, atol):
    err = float((actual - expected).abs().max())
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return err


def times(fn, device, repeats):
    for _ in range(5):
        fn()
    out = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            fn()
            end.record()
            end.synchronize()
            out.append(begin.elapsed_time(end))
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        result = fn()
        torch.cuda.synchronize(device)
        # Inclui saída e temporários; exclui pesos/entradas já alocados.
        peak = torch.cuda.max_memory_allocated(device) - before
        del result
    else:
        for _ in range(repeats):
            begin = time.perf_counter_ns()
            fn()
            out.append((time.perf_counter_ns() - begin) / 1e6)
        peak = None
    return {
        "p50_ms": statistics.median(out),
        "p95_ms": sorted(out)[math.ceil(.95 * len(out)) - 1],
        "peak_extra_allocated_bytes": peak,
    }


@torch.inference_mode()
def run(device_name, lengths, repeats, batch):
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA indisponível: FlashAttention não executado; nenhum fallback foi usado.")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    device = torch.device(device_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = base.TinyCausalLM("mha", max_length=max(lengths)).to(device, dtype=dtype).eval()
    modes = ["math", "flash"] if device.type == "cuda" else ["dense", "math", "online"]
    rtol, atol = (0.01, 0.003) if device.type == "cuda" else (1e-4, 3e-6)
    rows = []
    for t in lengths:
        ids = torch.randint(32, (batch, t), device=device)
        h = model.tok(ids) + model.pos(torch.arange(t, device=device))
        q, k, v = project(model.attn, model.norm1(h))
        ref = logits(model, ids, "math")
        attn_ref = attention(q, k, v, "math")
        original_err = logits_error(logits(model, ids, "dense"), model(ids), rtol, atol) if device.type == "cpu" else None
        for mode in modes:
            actual = logits(model, ids, mode)
            attn_actual = attention(q, k, v, mode)
            logit_err = logits_error(actual, ref, rtol, atol)
            attn_err = logits_error(attn_actual, attn_ref, rtol, atol)
            del actual, attn_actual
            rows.append({
                "tokens": t, "mode": mode, "max_logit_abs_error_vs_math": logit_err,
                "max_attention_abs_error_vs_math": attn_err,
                "max_dense_abs_error_vs_original": original_err,
                "attention": times(lambda: attention(q, k, v, mode), device, repeats),
                "prefill": times(lambda: logits(model, ids, mode), device, repeats),
            })
    return {
        "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
        "platform": platform.platform(), "device": device_name,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_capability": torch.cuda.get_device_capability(device) if device.type == "cuda" else None,
        "dtype": str(dtype), "batch": batch, "heads": model.attn.heads,
        "head_dim": model.attn.d, "cpu_threads": torch.get_num_threads(),
        "repeats": repeats, "warmup_per_mode": 5, "seed": 42, "rtol": rtol, "atol": atol,
        "flash_executed": "flash" in modes, "rows": rows
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 256, 1024])
    p.add_argument("--repeats", type=int, default=25)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if min(*a.lengths, a.repeats, a.batch) < 1:
        p.error("sequências, repetições e batch devem ser positivos")
    result = json.dumps(run(a.device, a.lengths, a.repeats, a.batch), indent=2)
    if a.output:
        a.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
