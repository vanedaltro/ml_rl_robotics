"""Mini Transformer causal: atenção MHA, memória delta e híbrido 3:1."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rope-yarn"))
from rope_yarn import MiniTransformer, N_KEYS, N_VALUES, Rotary, batch, rotate


def delta_step(state, q, k, v, decay, write):
    """S [B,H,Dv,Dk]; unit keys; decay and write [B,H,1]."""
    old = state * decay.unsqueeze(-1)
    error = v - (old @ k.unsqueeze(-1)).squeeze(-1)
    state = old + (write * error).unsqueeze(-1) * k.unsqueeze(-2)
    return state, (state @ q.unsqueeze(-1)).squeeze(-1)


def delta_sequence(q, k, v, decay, write, state=None):
    """q,k,v [B,H,T,D]. Didactic sequential forward, no optimized scan."""
    if state is None:
        state = v.new_zeros(*v.shape[:2], v.size(-1), k.size(-1))
    outputs = []
    for qt, kt, vt, at, bt in zip(
        q.unbind(2), k.unbind(2), v.unbind(2), decay.unbind(2), write.unbind(2)
    ):
        state, yt = delta_step(state, qt, kt, vt, at, bt)
        outputs.append(yt)
    return torch.stack(outputs, dim=2), state


class Block(nn.Module):
    def __init__(self, kind, width=32, heads=4):
        super().__init__()
        old = MiniTransformer(width, heads)
        self.kind, self.h, self.d = kind, heads, width // heads
        self.norm1, self.qkv, self.proj = old.norm1, old.qkv, old.proj
        self.norm2, self.ff = old.norm2, old.ff
        if kind == "delta":
            self.gates = nn.Linear(width, 2*heads)
            nn.init.zeros_(self.gates.weight)
            with torch.no_grad():
                self.gates.bias[:heads].fill_(5.0)
                self.gates.bias[heads:].fill_(1.5)

    def forward(self, x, config, pos, prev):
        b, t, w = x.shape
        u = self.norm1(x)
        q, k, v = self.qkv(u).view(b, t, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        if self.kind == "delta":
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            decay, write = self.gates(u).transpose(1, 2).sigmoid().chunk(2, dim=1)
            y, next_mem = delta_sequence(q, k, v, decay.unsqueeze(-1), write.unsqueeze(-1), prev)
        else:
            q, k = rotate(q, pos, config), rotate(k, pos, config)
            if prev is not None:
                k, v = torch.cat((prev[0], k), dim=2), torch.cat((prev[1], v), dim=2)
            allow = torch.arange(k.size(2), device=x.device)[None, :] <= pos[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow,
                                               scale=config.score_scale/math.sqrt(self.d))
            next_mem = (k, v)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, w))
        return x + self.ff(self.norm2(x)), next_mem


MODES = {
    "mha": ("mha",) * 4,
    "delta": ("delta",) * 4,
    "hybrid": ("delta", "delta", "delta", "mha"),
}


@dataclass(frozen=True)
class Memory:
    position: int
    layers: tuple
    rotary: Rotary

    @property
    def payload_bytes(self):
        tensors = (t for s in self.layers for t in (s if isinstance(s, tuple) else (s,)))
        return sum(t.numel()*t.element_size() for t in tensors)


class Model(nn.Module):
    def __init__(self, mode, width=32, heads=4):
        super().__init__()
        old = MiniTransformer(width, heads)
        self.key, self.val, self.norm3, self.head = old.key, old.val, old.norm3, old.head
        self.blocks = nn.ModuleList(Block(kind, width, heads) for kind in MODES[mode])

    def forward(self, keys, values, rotary=Rotary(), *, memory=None, return_memory=False):
        if keys.ndim != 2 or keys.shape != values.shape or not keys.size(1):
            raise ValueError("Esperados tensores [lote,tempo] não vazios.")
        if (memory is not None or return_memory) and (self.training or torch.is_grad_enabled()):
            raise ValueError("Use memória em eval() e inference_mode().")
        if memory is not None and memory.rotary != rotary:
            raise ValueError("A configuração posicional mudou.")
        start = 0 if memory is None else memory.position
        pos = torch.arange(start, start + keys.size(1), device=keys.device)
        x = self.key(keys) + self.val(values)
        states = []
        for i, block in enumerate(self.blocks):
            x, state = block(x, rotary, pos, None if memory is None else memory.layers[i])
            states.append(state)
        z = self.head(self.norm3(x))
        return (z, Memory(start + keys.size(1), tuple(states), rotary)) if return_memory else z


def controlled(g, n, length, distance, diversity):
    """Mesma distribuição de valores e alvo, exatamente D chaves distratoras."""
    if not (1 <= distance < length and 1 <= diversity <= min(length-2, N_KEYS-1)):
        raise ValueError("Distância ou diversidade incompatível.")
    keys, values, labels = batch(g, n, length, distance)
    target = keys[:, -1:]
    allowed = torch.arange(N_KEYS-1).expand(n, -1)
    pool = allowed.gather(1, torch.rand(n, N_KEYS-1, generator=g).argsort(1)[:, :diversity])
    pool = pool + (pool >= target).long()
    # Repete o conjunto uniformemente (até diferença de uma cópia) e embaralha.
    reps = torch.arange(length-2).expand(n, -1) % diversity
    shuffled = reps.gather(1, torch.rand(n, length-2, generator=g).argsort(1))
    mask = torch.arange(length) < length-1
    mask[length-1-distance] = False
    keys[:, mask] = pool.gather(1, shuffled)
    return keys, values, labels


def train(model, steps, seed, batch_size):
    rng = torch.Generator().manual_seed(1230+seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    losses = []
    for i in range(steps):
        length = 32 if i % 2 == 0 else 8 + i % 24
        x, v, y = batch(rng, batch_size, length)
        loss = F.cross_entropy(model(x, v)[:, -1], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i in (0, steps-1) or (i+1) % 100 == 0:
            losses.append([i+1, loss.item()])
    return losses


@torch.inference_mode()
def parity(model):
    x, v, _ = batch(torch.Generator().manual_seed(427), 3, 37, 30)
    cfg = Rotary("yarn", 8)
    all_z, all_mem = model(x, v, cfg, return_memory=True)
    state, z = None, []
    a = 0
    for b in (9, 10, 24, 37):
        chunk, state = model(x[:, a:b], v[:, a:b], cfg, memory=state, return_memory=True)
        z.append(chunk)
        a = b
    if state.position != 37 or state.payload_bytes != all_mem.payload_bytes:
        raise AssertionError("Estado de streaming incompatível")
    return (torch.cat(z, dim=1) - all_z).abs().max().item()


@torch.inference_mode()
def evaluate(model, examples):
    result = []
    cfg = Rotary("yarn", 8)
    for suite, length, dist, div, x, v, y in examples:
        hits, nll, count = 0, 0., len(y)
        for xx, vv, yy in zip(x.split(32), v.split(32), y.split(32)):
            z = model(xx, vv, cfg)[:, -1]
            hits += int((z.argmax(-1) == yy).sum())
            nll += F.cross_entropy(z, yy, reduction="sum").item()
        _, state = model(x[:1], v[:1], cfg, return_memory=True)
        result.append(dict(suite=suite, length=length, distance=dist, diversity=div,
                           hits=hits, n=count, nll=nll/count, payload_bytes=state.payload_bytes))
    return result


def experiment(steps, n, batch_size, seeds, modes=tuple(MODES)):
    g = torch.Generator().manual_seed(91271)
    ref_x, ref_v, ref_y = batch(g, n, 256, 8)
    examples = []
    for t in (16, 32, 64, 128, 256):
        examples.append(("distância fixa", t, 8, None, ref_x[:, -t:], ref_v[:, -t:], ref_y))
        examples.append(("alvo distante", t, t-4, None, *batch(g, n, t, t-4)))
    for d in (2, 8, 24):
        # G reiniciado: mesmo alvo, mesmo valor e mesmos valores distratores.
        examples.append(("interferência", 128, 96, d,
                         *controlled(torch.Generator().manual_seed(92771), n, 128, 96, d)))
    runs = []
    for mode in modes:
        for seed in seeds:
            torch.manual_seed(seed)
            model = Model(mode)
            losses = train(model, steps, seed, batch_size)
            model.eval()
            error = parity(model)
            if error > 3e-5:
                raise AssertionError(f"Falha na paridade: {mode} {error}")
            run = dict(mode=mode, seed=seed, params=sum(p.numel() for p in model.parameters()),
                       train_loss=losses, stream_max_abs=error, evaluation=evaluate(model, examples))
            runs.append(run)
            print(mode, seed, "loss", losses[-1][1], "paridade", error, flush=True)
    return dict(torch=torch.__version__, python=platform.python_version(), machine=platform.machine(),
                threads=torch.get_num_threads(), steps=steps, n=n, batch_size=batch_size,
                seeds=list(seeds), train_max_tokens=32, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 23])
    p.add_argument("--modes", nargs="+", choices=tuple(MODES), default=list(MODES))
    p.add_argument("--out", type=Path, default=Path("resultados.json"))
    a = p.parse_args()
    if min(a.steps, a.n, a.batch_size) < 1:
        p.error("passos, amostras e lote precisam ser positivos")
    torch.set_num_threads(1)
    a.out.write_text(json.dumps(experiment(a.steps, a.n, a.batch_size, a.seeds, a.modes),
                                ensure_ascii=False, indent=2)+"\n")
