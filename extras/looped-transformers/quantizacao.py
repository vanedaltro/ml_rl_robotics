"""Compare blocks with shared/independent weights, before/after INT8 storage."""
import argparse
import copy
import json
import platform
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from looped_transformer import Model, batch, latency, n_params, score, train


class Int8Linear(nn.Module):
    """Per-output-channel symmetric INT8; dequantize before FP32 matmul."""
    def __init__(self, linear):
        super().__init__()
        weight = linear.weight.detach()
        scale = weight.abs().amax(dim=1, keepdim=True) / 127
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        self.register_buffer("qweight", (weight / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def forward(self, x):
        weight = self.qweight.to(self.scale.dtype) * self.scale
        return F.linear(x, weight, self.bias)


def quantize(model):
    """Copy then quantize MLPs and readout; leave attention, norms/embeddings FP32."""
    quant = copy.deepcopy(model)
    for block in quant.blocks:
        for i in (0, 2):
            block.mlp[i] = Int8Linear(block.mlp[i])
    quant.output[1] = Int8Linear(quant.output[1])
    return quant.eval()


def payload(model):
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def run(cfg):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y = batch(cfg.test_size, cfg.nodes, cfg.hops, torch.Generator().manual_seed(900001))
    runs = []
    for seed in cfg.seeds:
        for arm, shared in (("loop", True), ("distinct", False)):
            torch.manual_seed(seed)
            base = train(Model(cfg.nodes, cfg.width, cfg.heads, cfg.depth, shared), seed, cfg)
            for precision, model in (("fp32", base), ("int8_partial", quantize(base))):
                row = dict(arm=arm, precision=precision, seed=seed,
                           architecture_params=n_params(base), block_calls=cfg.depth,
                           int8_values=sum(t.numel() for t in model.buffers() if t.dtype == torch.int8),
                           tensor_bytes=payload(model), accuracy=score(model, x, y),
                           **latency(model, x[:1]))
                runs.append(row)
                print(row, flush=True)
    return dict(task="synthetic pointer chasing", torch=torch.__version__,
                platform=platform.platform(), threads=1, test_seed=900001,
                config={k:v for k,v in vars(cfg).items() if k != "out"},
                scope="INT8 per output row in MLPs and final Linear; FP32 compute and attention",
                runs=runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("steps", 650), ("batch", 64), ("nodes", 10), ("hops", 3),
                          ("depth", 3), ("width", 32), ("heads", 4), ("test-size", 2048)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--out", type=Path, default=Path("resultados_quantizacao.json"))
    cfg = p.parse_args()
    cfg.out.write_text(json.dumps(run(cfg), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
