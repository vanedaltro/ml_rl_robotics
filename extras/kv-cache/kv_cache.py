"""Mini Transformer causal: MHA, GQA, MQA e MLA didático, em CPU."""
import argparse
import json
import math
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class KVCache:
    # Layout: [batch, posição, cabeças KV, canais].
    # MLA usa a primeira área para o latente e a segunda para a chave RoPE.
    first: torch.Tensor
    second: torch.Tensor
    used: int = 0

    @property
    def capacity(self):
        return self.first.size(1)

    @property
    def bytes_per_token(self):
        # Por token de UMA sequência, sem metadados/alocador.
        return self.allocated_bytes // (self.capacity * self.first.size(0))

    @property
    def allocated_bytes(self):
        return sum(x.numel() * x.element_size() for x in (self.first, self.second))

    @property
    def used_bytes(self):
        return self.bytes_per_token * self.used * self.first.size(0)

    def append(self, a, b):
        stop = self.used + a.size(1)
        if stop > self.capacity:
            raise ValueError("Cache sem capacidade para estes tokens")
        if b.size(1) != a.size(1):
            raise ValueError("K e V precisam de mesmo comprimento")
        self.first[:, self.used:stop].copy_(a)
        self.second[:, self.used:stop].copy_(b)
        self.used = stop
        return self.first[:, :stop], self.second[:, :stop]


def causal_mask(length, offset, key_length, device):
    q_pos = offset + torch.arange(length, device=device)
    k_pos = torch.arange(key_length, device=device)
    return k_pos[None, :] <= q_pos[:, None]


def probs(scores, offset, scale):
    length, total = scores.shape[-2:]
    visible = causal_mask(length, offset, total, scores.device)
    return (scores * scale).masked_fill(~visible, float("-inf")).softmax(dim=-1)


def rope(x, positions):
    """Gira pares adjacentes de elementos no último eixo de [B,T,H,D]."""
    d = x.size(-1)
    if d % 2:
        raise ValueError("O tamanho da parte rotativa deve ser par")
    freq = 10000 ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angles = positions[:, None] * freq
    cs, sn = angles.cos().to(x.dtype)[None, :, None], angles.sin().to(x.dtype)[None, :, None]
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cs - odd * sn, even * sn + odd * cs), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, mode, width=32, heads=4, head_dim=8, latent=8, rotary=4):
        super().__init__()
        self.mode, self.heads, self.d = mode, heads, head_dim
        self.latent, self.rotary = latent, rotary
        self.kv_heads = {"mha": heads, "gqa": heads // 2, "mqa": 1, "mla": 1}[mode]
        if self.kv_heads < 1 or heads % self.kv_heads:
            raise ValueError("Número incompatível de cabeças")
        self.q = nn.Linear(width, heads * head_dim, bias=False)
        self.out = nn.Linear(heads * head_dim, width, bias=False)
        if mode == "mla":
            self.down = nn.Linear(width, latent, bias=False)
            self.qr = nn.Linear(width, heads * rotary, bias=False)
            self.kr = nn.Linear(width, rotary, bias=False)
            self.uk = nn.Parameter(torch.empty(heads, latent, head_dim))
            self.uv = nn.Parameter(torch.empty(heads, latent, head_dim))
            nn.init.normal_(self.uk, std=latent ** -0.5)
            nn.init.normal_(self.uv, std=latent ** -0.5)
        else:
            self.k = nn.Linear(width, self.kv_heads * head_dim, bias=False)
            self.v = nn.Linear(width, self.kv_heads * head_dim, bias=False)

    def make_cache(self, batch, capacity):
        if batch < 1 or capacity < 1:
            raise ValueError("Batch e capacidade devem ser positivos")
        h = self.kv_heads
        a, b = (self.latent, self.rotary) if self.mode == "mla" else (self.d, self.d)
        w = self.q.weight
        return KVCache(w.new_empty(batch, capacity, h, a),
                       w.new_empty(batch, capacity, h, b))

    def forward(self, x, cache=None):
        b, t, _ = x.shape
        past = cache.used if cache is not None else 0
        q = self.q(x).reshape(b, t, self.heads, self.d)
        if self.mode != "mla":
            k = self.k(x).reshape(b, t, self.kv_heads, self.d)
            v = self.v(x).reshape(b, t, self.kv_heads, self.d)
            if cache is not None:
                k, v = cache.append(k, v)
            # g = grupo de K/V; r = cabeça Q dentro de cada grupo.
            q = q.reshape(b, t, self.kv_heads, -1, self.d)
            dots = torch.einsum("btgrd,bsgd->bgrts", q, k)
            z = torch.einsum("bgrts,bsgd->btgrd", probs(dots, past, self.d ** -0.5), v)
        else:
            positions = past + torch.arange(t, device=x.device)
            qr = rope(self.qr(x).reshape(b, t, self.heads, self.rotary), positions)
            kr = rope(self.kr(x).reshape(b, t, 1, self.rotary), positions)
            c = self.down(x)
            if cache is None:
                # Referência: reconstrói K/V de conteúdo para TODA a sequência.
                kc = torch.einsum("bsl,hld->bshd", c, self.uk)
                vc = torch.einsum("bsl,hld->bshd", c, self.uv)
                dots = torch.einsum("bthd,bshd->bhts", q, kc)
            else:
                c, kr = cache.append(c.unsqueeze(2), kr)
                c = c.squeeze(2)
                # q·(c W_k) == (q W_k^T)·c: não expande o prefixo por cabeça.
                q_absorbed = torch.einsum("bthd,hld->bthl", q, self.uk)
                dots = torch.einsum("bthl,bsl->bhts", q_absorbed, c)
            dots = dots + torch.einsum("bthr,bsr->bhts", qr, kr.squeeze(2))
            p = probs(dots, past, (self.d + self.rotary) ** -0.5)
            if cache is None:
                z = torch.einsum("bhts,bshd->bthd", p, vc)
            else:
                # (sum p*c) W_v: expande só o resultado, não o histórico.
                z_latent = torch.einsum("bhts,bsl->bthl", p, c)
                z = torch.einsum("bthl,hld->bthd", z_latent, self.uv)
        return self.out(z.reshape(b, t, self.heads * self.d))


class TinyCausalLM(nn.Module):
    """Mesmo esqueleto do cap. 18: embeddings, um bloco residual e saída."""
    def __init__(self, mode, max_length=1024, vocab_size=32):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, 32)
        self.pos = nn.Embedding(max_length, 32)
        self.norm1 = nn.LayerNorm(32)
        self.attn = Attention(mode)
        self.norm2 = nn.LayerNorm(32)
        self.ff = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        self.norm3 = nn.LayerNorm(32)
        self.head = nn.Linear(32, vocab_size, bias=False)

    def forward(self, ids, cache=None):
        if ids.ndim != 2 or ids.size(1) == 0:
            raise ValueError("Forneça pelo menos um token por sequência [batch, tokens]")
        if cache is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError("O cache mutável é para eval() e inference_mode()")
        past = cache.used if cache is not None else 0
        if past + ids.size(1) > self.pos.num_embeddings:
            raise ValueError("Comprimento supera a tabela de posições do mini modelo")
        pos = past + torch.arange(ids.size(1), device=ids.device)
        h = self.tok(ids) + self.pos(pos)
        h = h + self.attn(self.norm1(h), cache)
        return self.head(self.norm3(h + self.ff(self.norm2(h))))


@torch.inference_mode()
def chunk_logits(model, ids, sizes):
    if any(k < 1 for k in sizes) or sum(sizes) != ids.size(1):
        raise ValueError("A soma dos blocos deve ser o tamanho da sequência")
    cache = model.attn.make_cache(ids.size(0), ids.size(1))
    logits = torch.cat([model(chunk, cache) for chunk in ids.split(sizes, dim=1)], dim=1)
    return logits, cache


@torch.inference_mode()
def greedy(model, prefix, new_tokens, cached):
    if new_tokens < 0:
        raise ValueError("new_tokens não pode ser negativo")
    if new_tokens == 0:
        return prefix
    capacity = prefix.size(1) + new_tokens
    cache = model.attn.make_cache(prefix.size(0), capacity) if cached else None
    out = prefix
    logits = model(out, cache)[:, -1]
    for i in range(new_tokens):
        token = logits.argmax(-1, keepdim=True)
        out = torch.cat((out, token), dim=1)
        if i + 1 < new_tokens:
            logits = model(token, cache)[:, -1] if cached else model(out)[:, -1]
    return out


def p95(samples):
    return sorted(samples)[math.ceil(0.95 * len(samples)) - 1]


@torch.inference_mode()
def benchmark(model, prompt, steps, repeats):
    # Tempo ponta a ponta no mini fluxo: inclui prefill/alocação e argmax.
    rows = {}
    for cached in (False, True):
        for _ in range(3):
            greedy(model, prompt, steps, cached)
    timings = {False: [], True: []}
    # Alterna quem começa para mitigar viés de ordem.
    for i in range(repeats):
        for cached in ((False, True) if i % 2 == 0 else (True, False)):
            t = time.perf_counter_ns()
            greedy(model, prompt, steps, cached)
            timings[cached].append((time.perf_counter_ns() - t) / 1e6)
    for cached in timings:
        vals = timings[cached]
        rows["com_cache" if cached else "sem_cache"] = {
            "p50_ms": statistics.median(vals), "p95_ms": p95(vals)
        }
    return rows


@torch.inference_mode()
def run(prompt_length=128, steps=16, repeats=21):
    torch.set_num_threads(1)
    if prompt_length < 1 or steps < 1 or repeats < 1 or prompt_length + steps > 1024:
        raise ValueError("Use comprimentos positivos com prompt + geração <= 1024")
    g = torch.Generator().manual_seed(2026)
    ids = torch.randint(32, (2, 19), generator=g)
    prompt = torch.randint(32, (1, prompt_length), generator=g)
    result = {
        "torch": torch.__version__, "platform": platform.platform(),
        "device": "cpu", "threads": 1, "dtype": "float32", "model_seed": 42,
        "example_seed": 2026, "trained": False, "layers": 1, "q_heads": 4,
        "head_dim": 8, "latent_dim": 8, "rotary_dim": 4, "vocab_size": 32,
        "parity_batch": 2, "parity_length": 19, "chunk_sizes": [5, 2, 7, 5],
        "benchmark_batch": 1, "prompt_tokens": prompt_length, "new_tokens": steps,
        "repeats": repeats, "timing_scope": "end_to_end_including_prefill_and_allocation",
        "runs": {},
    }
    for mode in ("mha", "gqa", "mqa", "mla"):
        torch.manual_seed(42)
        model = TinyCausalLM(mode).eval()
        ref = model(ids)
        tok, _ = chunk_logits(model, ids, [1] * ids.size(1))
        chunk, cache = chunk_logits(model, ids, [5, 2, 7, 5])
        torch.testing.assert_close(tok, ref, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(chunk, ref, atol=2e-6, rtol=1e-5)
        full_ids = greedy(model, prompt, steps, False)
        cached_ids = greedy(model, prompt, steps, True)
        torch.testing.assert_close(cached_ids, full_ids)
        result["runs"][mode] = {
            "bytes_per_token_sequence": cache.bytes_per_token,
            "max_abs_logits_token": (tok - ref).abs().max().item(),
            "max_abs_logits_chunk": (chunk - ref).abs().max().item(),
            "greedy_equal": True, "generated_ids": cached_ids[0, -steps:].tolist(),
            "timing": benchmark(model, prompt, steps, repeats),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--new-tokens", type=int, default=16)
    p.add_argument("--repeats", type=int, default=21)
    p.add_argument("--out", type=Path, default=Path("resultados.json"))
    a = p.parse_args()
    r = run(a.prompt, a.new_tokens, a.repeats)
    text = json.dumps(r, indent=2, ensure_ascii=False)
    a.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
