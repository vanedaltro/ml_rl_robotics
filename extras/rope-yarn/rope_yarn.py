"""RoPE, interpolação e YaRN no mini Transformer causal, em CPU."""
from dataclasses import dataclass
import argparse
import json
import math
import platform
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

N_KEYS = 32
N_VALUES = 8


@dataclass(frozen=True)
class Rotary:
    """Configuração fixa por sequência, incluindo prefill e todo o decode."""
    mode: str = "rope"
    factor: float = 1.0
    train_length: int = 32
    base: float = 10_000.0
    alpha: float = 1.0
    beta: float = 4.0  # Limiar didático para nossa janela de 32, não o do Llama.

    def __post_init__(self):
        if self.mode not in ("rope", "pi", "yarn") or self.factor < 1:
            raise ValueError("Use rope/pi/yarn com fator >= 1")
        if self.train_length < 1 or not 0 < self.alpha < self.beta or self.base <= 1:
            raise ValueError("Parâmetros de posição inválidos")

    def frequencies(self, dim, device, dtype):
        if dim < 2 or dim % 2:
            raise ValueError("RoPE gira pares de canais; use dimensão par")
        omega = self.base ** (-torch.arange(0, dim, 2, device=device, dtype=dtype) / dim)
        if self.mode == "rope" or self.factor == 1:
            return omega
        if self.mode == "pi":
            return omega / self.factor
        rotations = self.train_length * omega / (2 * math.pi)
        gamma = ((rotations - self.alpha) / (self.beta - self.alpha)).clamp(0, 1)
        return (1 - gamma) * omega / self.factor + gamma * omega

    @property
    def score_scale(self):
        # Eq. 14–15 de YaRN: escala amostral de logits, além de 1/sqrt(d).
        # Equivale a multiplicar Q e K por 1 + 0.1 log(fator).
        return (1 + 0.1 * math.log(self.factor)) ** 2 if self.mode == "yarn" else 1.0


def rotate(x, positions, config):
    """x [B,H,T,D]; posições absolutas [T]. Multiplica cada par por R(θ)."""
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    angles = positions[:, None] * config.frequencies(x.size(-1), x.device, dtype)
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*c - b*s, a*s + b*c), dim=-1).flatten(-2)


@dataclass
class Cache:
    config: Rotary
    k: torch.Tensor
    v: torch.Tensor
    used: int = 0

    @property
    def capacity(self):
        return self.k.size(-2)


class MiniTransformer(nn.Module):
    """Adaptação do mini Transformer anterior: um bloco causal pré-normalizado."""
    def __init__(self, width=32, heads=4):
        super().__init__()
        if heads < 1 or width % (2*heads):
            raise ValueError("A dimensão de cada cabeça precisa ser par")
        self.width, self.heads, self.dim = width, heads, width // heads
        # Cada token do laboratório carrega uma chave e um valor, ou só a chave
        # no token de consulta. Dois embeddings de conteúdo; nenhum de posição.
        self.key = nn.Embedding(N_KEYS, width)
        self.val = nn.Embedding(N_VALUES + 1, width)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))
        self.norm3 = nn.LayerNorm(width)
        self.head = nn.Linear(width, N_VALUES, bias=False)

    def make_cache(self, batch, capacity, config):
        if batch < 1 or capacity < 1:
            raise ValueError("Capacidade e lote devem ser positivos")
        k, v = [self.qkv.weight.new_empty(batch, self.heads, capacity, self.dim) for _ in range(2)]
        return Cache(config, k, v)

    def forward(self, keys, values, config=Rotary(), cache=None):
        b, t = keys.shape
        if t == 0 or values.shape != keys.shape:
            raise ValueError("Esperadas sequências não vazias e de mesmo formato")
        past = 0 if cache is None else cache.used
        pos = past + torch.arange(t, device=keys.device)
        x = self.key(keys) + self.val(values)
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, self.dim).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, pos, config), rotate(k, pos, config)
        if cache is not None:
            if self.training or torch.is_grad_enabled():
                raise ValueError("Cache é só para inferência em eval() e inference_mode()")
            if cache.config != config:
                raise ValueError("RoPE mudou; recrie o cache a partir do prefixo")
            if b != cache.k.size(0) or past+t > cache.capacity:
                raise ValueError("Lote ou capacidade incompatível com o cache")
            cache.k[:, :, past:past+t].copy_(k)
            cache.v[:, :, past:past+t].copy_(v)
            cache.used += t
            k, v = cache.k[:, :, :cache.used], cache.v[:, :, :cache.used]
        allowed = torch.arange(k.size(-2), device=keys.device)[None, :] <= pos[:, None]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                           scale=config.score_scale / math.sqrt(self.dim))
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, self.width))
        x = x + self.ff(self.norm2(x))
        return self.head(self.norm3(x))


def batch(rng, n, length, distance=None):
    """Distância = índice da consulta menos índice do registro-alvo."""
    if length < 2 or distance is not None and not 1 <= distance < length:
        raise ValueError("Distância precisa caber na sequência")
    if distance is None:
        ds = torch.randint(1, length, (n,), generator=rng)
    else:
        ds = torch.full((n,), distance, dtype=torch.long)
    target_key = torch.randint(N_KEYS, (n,), generator=rng)
    distractors = torch.randint(N_KEYS-1, (n, length), generator=rng)
    keys = distractors + (distractors >= target_key[:, None]).long()
    values = torch.randint(N_VALUES, (n, length), generator=rng)
    row = torch.arange(n)
    slots = length-1-ds
    labels = values[row, slots].clone()
    keys[row, slots] = keys[:, -1] = target_key
    values[:, -1] = N_VALUES
    return keys, values, labels


def fit(seed, steps):
    torch.manual_seed(seed)
    model = MiniTransformer()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(1230 + seed)
    train = []
    for step in range(steps):
        length = 32 if step % 2 == 0 else (8 + step % 24)
        x, v, y = batch(rng, 64, length)
        loss = F.cross_entropy(model(x, v)[:, -1], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
            train.append([step+1, loss.item()])
    return model.eval(), train


@torch.inference_mode()
def evaluate(model, examples, configs):
    stats = []
    for (length, distance), (x, v, labels) in examples.items():
        for config in configs:
            z = model(x, v, config)[:, -1]
            stats.append(dict(length=length, distance=distance, mode=config.mode,
                              hits=int((z.argmax(-1) == labels).sum()), n=len(labels),
                              nll=F.cross_entropy(z, labels).item()))
    return stats


@torch.inference_mode()
def parity(model, config):
    x, v, _ = batch(torch.Generator().manual_seed(9053), 2, 128, 97)
    expected = model(x, v, config)
    cache = model.make_cache(2, 128, config)
    pieces = []
    start = 0
    # Prefill, decode unitário e dois blocos com offsets não triviais.
    for size in (21, 1, 13, 93):
        end = start + size
        pieces.append(model(x[:, start:end], v[:, start:end], config, cache))
        start = end
    return (expected - torch.cat(pieces, dim=1)).abs().max().item()


def experiment(steps=800, n=256, seeds=(7, 13, 23)):
    cfgs = (Rotary(), Rotary("pi", 4), Rotary("yarn", 4))
    # Distâncias curtas iguais ao variar T. Longas excedem 31, o teto do treino.
    grid = {32: (4, 16, 28), 64: (4, 16, 28, 48, 60), 128: (4, 16, 28, 48, 60, 92, 120)}
    evaluation_rng = torch.Generator().manual_seed(91271)
    examples = {}
    for d in sorted({d for ds in grid.values() for d in ds}):
        # Para a mesma distância, os exemplos curtos são sufixos exatos
        # dos longos. Só acrescentamos distratores antes do prefixo comum.
        x, v, y = batch(evaluation_rng, n, max(grid), d)
        for length, ds in grid.items():
            if d in ds:
                examples[length,d] = (x[:, -length:], v[:, -length:], y)
    runs = []
    for seed in seeds:
        model, train = fit(seed, steps)
        errors = {c.mode: parity(model, c) for c in cfgs}
        if max(errors.values()) > 2e-5:
            raise RuntimeError(f"Falhou paridade com cache: {errors}")
        runs.append(dict(seed=seed, train_loss=train, parity_max_abs=errors,
                         cells=evaluate(model,examples,cfgs)))
        print(f"seed={seed}, loss inicial/final={train[0][1]:.4f}/{train[-1][1]:.4f}",flush=True)
    return dict(torch=torch.__version__, platform=platform.machine(),
                threads=torch.get_num_threads(), steps=steps, n_per_cell=n, chance=1/N_VALUES,
                parameters=sum(p.numel() for p in model.parameters()),
                grid=grid, settings=[c.__dict__ for c in cfgs], runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7,13,23])
    parser.add_argument("--out", type=Path, default=Path("resultados.json"))
    args = parser.parse_args()
    if args.steps < 1 or args.n < 1:
        parser.error("steps e n precisam ser positivos")
    torch.set_num_threads(1)
    results = experiment(args.steps,args.n,tuple(args.seeds))
    args.out.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")
