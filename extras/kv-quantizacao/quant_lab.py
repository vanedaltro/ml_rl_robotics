"""Quantização do cache no TinyCausalLM do episódio KV cache; CPU, sem kernel fundido."""
import argparse
import importlib.util
import json
import math
import platform
from pathlib import Path
import statistics
import sys
import time
from dataclasses import dataclass

import torch
from torch.nn.functional import cross_entropy

BASE = Path(__file__).resolve().parents[1] / "kv-cache" / "kv_cache.py"
spec = importlib.util.spec_from_file_location("kv_cache_base", BASE)
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)

KEYS, VALUES, VOCAB = 16, 8, 144
GROUP, RESIDUAL = 8, 8
MODES = {"fp32": None, "8b": 8, "4b": 4, "2b": 2}


def pack(q, bits):
    if bits not in (2, 4, 8) or q.size(-1) % (8 // bits):
        raise ValueError("Alinhamento ou quantidade de bits inválida")
    n = 8 // bits
    shifts = torch.arange(0, 8, bits, device=q.device)
    return (q.to(torch.int32).unflatten(-1, (-1, n)) << shifts).sum(-1).to(torch.uint8)


def unpack(p, bits):
    shifts = torch.arange(0, 8, bits, device=p.device)
    return ((p[..., None].to(torch.int32) >> shifts) & ((1 << bits) - 1)).flatten(-2)


def nbytes(*items):
    return sum(x.numel() * x.element_size() for x in items)


@dataclass
class Codes:
    packed: torch.Tensor
    low: torch.Tensor
    step: torch.Tensor
    bits: int

    @property
    def bytes(self):
        return nbytes(self.packed, self.low, self.step)

    def decode(self):
        return self.low + self.step * unpack(self.packed, self.bits)


def encode(x, bits):
    # Redução no último eixo. Escala e mínimo são guardados em FP32.
    low = x.amin(-1, keepdim=True)
    span = x.amax(-1, keepdim=True) - low
    levels = (1 << bits) - 1
    step = torch.where(span > 0, span / levels, torch.ones_like(span))
    q = ((x - low) / step).round().clamp_(0, levels)
    return Codes(pack(q, bits), low, step, bits)


class PackedCache:
    """Mantém blocos antigos empacotados e uma cauda recente em FP32."""
    def __init__(self, capacity, bits, group=GROUP, residual=RESIDUAL):
        if capacity < 1 or bits not in (2, 4, 8) or group < 1 or group % (8 // bits) or residual < 0:
            raise ValueError("Capacidade, bits, grupo ou residual inválido")
        self.capacity, self.bits, self.group, self.residual = capacity, bits, group, residual
        self.used, self.blocks, self.tail = 0, [], None

    @property
    def used_bytes(self):
        return sum(k.bytes + v.bytes for k, v in self.blocks) + (
            0 if self.tail is None else nbytes(*self.tail)
        )

    def append(self, k, v):
        if k.shape != v.shape or k.ndim != 4 or k.size(-1) % self.group:
            raise ValueError("K/V devem ter shape igual [B,T,H,D] e D alinhado")
        if k.dtype != torch.float32 or v.dtype != torch.float32:
            raise ValueError("Laboratório usa cache de referência em FP32")
        if self.used + k.size(1) > self.capacity:
            raise ValueError("Cache sem capacidade")
        self.used += k.size(1)
        if self.tail is not None:
            k, v = (torch.cat((old, new), dim=1) for old, new in zip(self.tail, (k, v)))
        flush = max(0, k.size(1) - self.residual) // self.group * self.group
        # Para K: agrupa tempos do mesmo canal. Para V: agrupa canais do mesmo token.
        for kc, vc in zip(k[:, :flush].split(self.group, dim=1),
                          v[:, :flush].split(self.group, dim=1)):
            if kc.size(1):
                self.blocks.append((encode(kc.movedim(1, -1), self.bits),
                                    encode(vc.unflatten(-1, (-1, self.group)), self.bits)))
        # Cópia própria: a vista não deve manter o prefixo FP32 vivo no cache.
        self.tail = (k[:, flush:].clone(), v[:, flush:].clone())
        return (torch.cat([a.decode().movedim(-1, 1) for a, _ in self.blocks] + [self.tail[0]], dim=1),
                torch.cat([b.decode().flatten(-2) for _, b in self.blocks] + [self.tail[1]], dim=1))


def batch_data(n, length, rng, distance=None):
    """Último token pergunta pela chave. Um único registro contém a resposta."""
    truth_key = torch.randint(KEYS, (n, 1), generator=rng)
    truth_val = torch.randint(VALUES, (n, 1), generator=rng)
    keys = torch.randint(KEYS - 1, (n, length - 1), generator=rng)
    keys = keys + (keys >= truth_key)
    vals = torch.randint(VALUES, (n, length - 1), generator=rng)
    ids = keys * VALUES + vals
    loc = (torch.randint(length - 1, (n, 1), generator=rng) if distance is None
           else torch.full((n, 1), length - 1 - distance))
    ids.scatter_(1, loc, truth_key * VALUES + truth_val)
    return torch.cat((ids, KEYS * VALUES + truth_key), dim=1), truth_val.flatten()


def train(seed, steps):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 100)
    model = base.TinyCausalLM("mha", max_length=128, vocab_size=VOCAB)
    # Viés didático: token de registro começa com identidade da chave e do
    # valor separadas em canais; todos os parâmetros ainda são treináveis.
    with torch.no_grad():
        model.tok.weight.mul_(0.05)
        model.pos.weight.mul_(0.05)
        for key in range(KEYS):
            model.tok.weight[key * VALUES:(key + 1) * VALUES, key] += 2
            model.tok.weight[KEYS * VALUES + key, key] += 2
        for val in range(VALUES):
            model.tok.weight[val:KEYS * VALUES:VALUES, KEYS + val] += 2
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for i in range(steps):
        length = ((8, 16, 32) if i < steps // 3 else (32, 64, 128))[i % 3]
        ids, y = batch_data(48, length, g)
        opt.zero_grad(set_to_none=True)
        loss = cross_entropy(model(ids)[:, -1], y)
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def predict(model, ids, bits=None):
    b, t = ids.shape
    cache = model.attn.make_cache(b, t) if bits is None else PackedCache(t, bits)
    model(ids[:, :-1], cache)
    logits = model(ids[:, -1:], cache)[:, -1]
    return logits, cache.used_bytes / b


@torch.inference_mode()
def evaluate(model, samples, seed=10001):
    rng = torch.Generator().manual_seed(seed)
    rows = []
    snap = {name: x.clone() for name, x in model.state_dict().items()}
    for t in (32, 64, 128):
        for distance in (4, t // 2, t - 4):
            ids, y = batch_data(samples, t, rng, distance)
            expected = model(ids)[:, -1]
            for mode, bits in MODES.items():
                chunks = [predict(model, chunk, bits) for chunk in ids.split(32)]
                actual = torch.cat([logits for logits, _ in chunks])
                allocated = chunks[0][1]
                if bits is None:
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                pred, ref = actual.argmax(-1), expected.argmax(-1)
                rows.append(dict(length=t, distance=distance, mode=mode, bytes=int(allocated),
                                 bytes_per_token=allocated / t, n=samples,
                                 hits=(pred == y).sum().item(),
                                 changed=(pred != ref).sum().item(),
                                 fp32_hits_lost=((ref == y) & (pred != y)).sum().item(),
                                 fp32_errors_fixed=((ref != y) & (pred == y)).sum().item(),
                                 logits_mae=(actual - expected).abs().mean().item(),
                                 logits_max_error=(actual - expected).abs().max().item()))
    for name, x in model.state_dict().items():
        if not torch.equal(x, snap[name]):
            raise RuntimeError(f"Parâmetro modificado: {name}")
    return rows


@torch.inference_mode()
def timing(model, seed):
    x, _ = batch_data(1, 128, torch.Generator().manual_seed(seed))
    buckets = {mode: [] for mode in MODES}
    for i in range(24):
        order = list(MODES)
        if i % 2:
            order.reverse()
        for mode in order:
            start = time.perf_counter_ns()
            predict(model, x, MODES[mode])
            ms = (time.perf_counter_ns() - start) / 1e6
            if i >= 4:
                buckets[mode].append(ms)
    return {m: dict(p50_ms=statistics.median(v),p95_ms=sorted(v)[math.ceil(.95*len(v))-1])
            for m, v in buckets.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--samples", type=int, default=384)
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    p.add_argument("--out", type=Path, default=Path("resultados.json"))
    a = p.parse_args()
    if min(a.steps, a.samples) <= 0:
        p.error("steps e samples devem ser positivos")
    torch.set_num_threads(1)
    result = dict(torch=torch.__version__, platform=platform.platform(), threads=1, device="cpu",
                  steps=a.steps, samples=a.samples, seed_protocol="avaliação emparelhada dentro de cada semente",
                  group=GROUP, residual_min=RESIDUAL, runs=[])
    for seed in a.seeds:
        model = train(seed, a.steps)
        result["runs"].append(dict(seed=seed, rows=evaluate(model, a.samples, 10001 + seed),
                                   timing_cpu_batch1_128_prefill_and_query=timing(model, seed)))
        a.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"seed {seed} concluída", flush=True)


if __name__ == "__main__":
    main()
