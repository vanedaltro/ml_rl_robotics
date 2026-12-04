"""A small, CPU-friendly, non-causal Looped Transformer on pointer chasing."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn


def batch(size, nodes, hops, rng):
    """Rows of random maps f; query x; target f applied hops times to x."""
    mapping = torch.randint(nodes, (size, nodes), generator=rng)
    query = torch.randint(nodes, (size,), generator=rng)
    end = query
    for _ in range(hops):
        end = mapping.gather(1, end[:, None]).squeeze(1)
    return torch.cat([mapping, query[:, None]], dim=1), end


class Block(nn.Module):
    """Pre-norm residual self-attention followed by a residual MLP."""

    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Linear(2 * width, width))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class Model(nn.Module):
    def __init__(self, nodes=10, width=32, heads=4, depth=3, shared=True):
        super().__init__()
        self.depth, self.shared = depth, shared
        self.value = nn.Embedding(nodes, width)
        self.position = nn.Embedding(nodes + 1, width)
        self.blocks = nn.ModuleList(Block(width, heads)
                                    for _ in range(1 if shared else depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, nodes))

    def forward(self, tokens, steps=None, *, repeat_middle=1, damp=False):
        count = self.depth if steps is None else steps
        if count < 1 or (not self.shared and count != self.depth):
            raise ValueError("Número de aplicações incompatível com o modelo.")
        if repeat_middle < 1 or (self.shared and repeat_middle != 1):
            raise ValueError("O retrofit deste laboratório é só para a pilha distinta.")
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.value(tokens) + self.position(positions)
        for index in range(count):
            block = self.blocks[0 if self.shared else index]
            n = repeat_middle if not self.shared and index == count // 2 else 1
            for _ in range(n):
                y = block(x)
                x = x + (y - x) / n if damp and n > 1 else y
        return self.output(x[:, -1])


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train(model, seed, cfg):
    g = torch.Generator().manual_seed(seed + 100_000)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    for _ in range(cfg.steps):
        x, y = batch(cfg.batch, cfg.nodes, cfg.hops, g)
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def score(model, x, y, **kwargs):
    matches = sum((model(xb, **kwargs).argmax(1) == yb).sum().item()
                  for xb, yb in zip(x.split(256), y.split(256)))
    return matches / len(y)


@torch.inference_mode()
def latency(model, x, **kwargs):
    for _ in range(10):
        model(x, **kwargs)
    samples = []
    for _ in range(101):
        start = time.perf_counter_ns()
        model(x, **kwargs)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"p50_ms": statistics.median(samples), "p95_ms": sorted(samples)[95]}


def run(cfg):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if cfg.depth < 2:
        raise ValueError("Use depth >= 2 para incluir baselines distintos.")
    x, y = batch(cfg.test_size, cfg.nodes, cfg.hops,
                 torch.Generator().manual_seed(900_001))
    query = x[:, -1]
    copy1 = x.gather(1, query[:, None]).squeeze(1)
    rows = []
    options = {"single": (1, True), "loop": (cfg.depth, True),
               "distinct": (cfg.depth, False)}
    for seed in cfg.seeds:
        for arm, (depth, shared) in options.items():
            torch.manual_seed(seed)
            model = train(Model(cfg.nodes, cfg.width, cfg.heads, depth, shared), seed, cfg)
            row = {"arm": arm, "seed": seed, "params": n_params(model),
                   "block_calls": depth, "accuracy": score(model, x, y),
                   "latency_batch_1": latency(model, x[:1])}
            if arm == "loop":
                row["depth_sweep"] = [
                    {"steps": k, "accuracy": score(model, x, y, steps=k),
                     **latency(model, x[:1], steps=k)}
                    for k in range(1, cfg.depth + 4)
                ]
            if arm == "distinct":
                row["retrofit"] = [
                    {"repeat_middle": repeat, "damp": damp,
                     "block_calls": depth + repeat - 1,
                     "accuracy": score(model, x, y, repeat_middle=repeat, damp=damp),
                     **latency(model, x[:1], repeat_middle=repeat, damp=damp)}
                    for repeat in (2, 3) for damp in (False, True)
                ]
            rows.append(row)
            print(f"{arm:8} seed={seed:2} params={row['params']:5} acurácia={row['accuracy']:.2%}",
                  flush=True)
    return {
        "experiment": "classificação de destino em mapas aleatórios sintéticos",
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "platform": platform.platform(), "machine": platform.machine(),
                "device": "CPU", "torch_threads": 1},
        "config": {k: v for k, v in vars(cfg).items() if k != "out"},
        "test_seed": 900_001,
        "baselines": {"uniform_in_expectation": 1 / cfg.nodes,
                      "return_start": (query == y).float().mean().item(),
                      "return_after_one_hop": (copy1 == y).float().mean().item()},
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--hops", type=int, default=3)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--test-size", type=int, default=2048)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--out", type=Path, default=Path("resultados.json"))
    cfg = parser.parse_args()
    cfg.out.write_text(json.dumps(run(cfg), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
