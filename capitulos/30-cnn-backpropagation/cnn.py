"""CNN didática: NumPy faz os dois passes; PyTorch só confere."""
import argparse
import json
import platform

import numpy as np


def conv2d(x, w, b):
    """Correlação cruzada NCHW, stride 1, sem padding."""
    n, c, h, width = x.shape
    f, ci, kh, kw = w.shape
    assert c == ci and b.shape == (f,) and h >= kh and width >= kw
    z = np.empty((n, f, h-kh+1, width-kw+1), dtype=np.float64)
    for i in range(z.shape[2]):
        for j in range(z.shape[3]):
            janela = x[:, :, i:i+kh, j:j+kw]
            z[:, :, i, j] = np.einsum("nchw,fchw->nf", janela, w) + b
    return z


def conv2d_backward(dz, x, w):
    """Os filtros e pixels recebem contribuições de todas as janelas."""
    kh, kw = w.shape[-2:]
    dx, dw = np.zeros_like(x), np.zeros_like(w)
    for i in range(dz.shape[2]):
        for j in range(dz.shape[3]):
            g = dz[:, :, i, j]
            janela = x[:, :, i:i+kh, j:j+kw]
            dw += np.einsum("nf,nchw->fchw", g, janela)
            dx[:, :, i:i+kh, j:j+kw] += np.einsum("nf,fchw->nchw", g, w)
    return dx, dw, dz.sum(axis=(0, 2, 3))


def pool(x, kernel=2, stride=2):
    """MaxPool em cada canal. Empate: primeiro máximo na ordem linha-coluna."""
    n, c, h, w = x.shape
    assert 1 <= kernel <= min(h, w) and stride >= 1
    y = np.empty((n, c, (h-kernel)//stride+1, (w-kernel)//stride+1),
                 dtype=x.dtype)
    arg = np.empty(y.shape, dtype=np.intp)
    for i in range(y.shape[2]):
        for j in range(y.shape[3]):
            janela = x[:, :, i*stride:i*stride+kernel,
                       j*stride:j*stride+kernel].reshape(n, c, -1)
            arg[:, :, i, j] = janela.argmax(axis=2)
            y[:, :, i, j] = np.take_along_axis(
                janela, arg[:, :, i, j, None], axis=2)[..., 0]
    return y, arg


def pool_backward(dy, arg, shape, kernel=2, stride=2):
    dx = np.zeros(shape, dtype=dy.dtype)
    batch, canal = np.ogrid[:shape[0], :shape[1]]
    for i in range(dy.shape[2]):
        for j in range(dy.shape[3]):
            k = arg[:, :, i, j]
            # Aqui cada par (batch, canal) aponta para uma posição distinta.
            # Janelas diferentes podem escolher o mesmo pixel: some com +=.
            dx[batch, canal, i*stride + k//kernel,
               j*stride + k%kernel] += dy[:, :, i, j]
    return dx


def cross_entropy(logits, targets):
    """Log-softmax estável e média do lote. Alvos: índices inteiros."""
    n = len(targets)
    assert logits.shape[0] == n and n > 0
    u = logits - logits.max(axis=1, keepdims=True)
    log_p = u - np.log(np.exp(u).sum(axis=1, keepdims=True))
    loss = -log_p[np.arange(n), targets].mean()
    dlogits = np.exp(log_p)
    dlogits[np.arange(n), targets] -= 1
    return float(loss), dlogits / n


def forward(t, targets):
    z = conv2d(t["x"], t["w_conv"], t["b_conv"])
    a = np.maximum(z, 0.0)
    p, arg = pool(a)
    flat = p.reshape(len(p), -1)
    logits = flat @ t["w_linear"] + t["b_linear"]
    loss, dl = cross_entropy(logits, targets)
    return loss, (z, p, arg, flat, dl), logits


def backward(t, cache):
    z, p, arg, flat, dlogits = cache
    dflat = dlogits @ t["w_linear"].T
    da = pool_backward(dflat.reshape(p.shape), arg, z.shape)
    dz = da * (z > 0)
    dx, dw, db = conv2d_backward(dz, t["x"], t["w_conv"])
    return {"x": dx, "w_conv": dw, "b_conv": db,
            "w_linear": flat.T @ dlogits, "b_linear": dlogits.sum(axis=0)}


def exemplo(seed=42):
    rng = np.random.default_rng(seed)
    t = {"x": rng.normal(size=(2, 2, 6, 6)),
         "w_conv": rng.normal(scale=.2, size=(2, 2, 3, 3)),
         "b_conv": np.array([.12, -.08]),
         "w_linear": rng.normal(scale=.25, size=(8, 3)),
         "b_linear": np.array([.1, -.1, .2])}
    return t, np.array([1, 2])


def diferencas_finitas(t, targets, eps=1e-5):
    """Checa todas as coordenadas e sinaliza amostras perto de kinks."""
    _, (z0, p0, arg0, *_), _ = forward(t, targets)
    grads = {k: np.zeros_like(v) for k, v in t.items()}
    skipped = {k: 0 for k in t}
    for nome, tensor in t.items():
        for idx in np.ndindex(tensor.shape):
            v = tensor[idx]
            try:
                tensor[idx] = v + eps
                mais, (zp, _, ip, *_), _ = forward(t, targets)
                tensor[idx] = v - eps
                menos, (zm, _, im, *_), _ = forward(t, targets)
            finally:
                tensor[idx] = v
            stable = (np.array_equal(z0 > 0, zp > 0)
                      and np.array_equal(z0 > 0, zm > 0)
                      and np.array_equal(arg0[p0 > 0], ip[p0 > 0])
                      and np.array_equal(arg0[p0 > 0], im[p0 > 0]))
            if stable:
                grads[nome][idx] = (mais - menos) / (2 * eps)
            else:
                grads[nome][idx] = np.nan
                skipped[nome] += 1
    return grads, skipped


def torch_gradientes(t, targets):
    import torch
    import torch.nn.functional as F

    v = {k: torch.tensor(a, dtype=torch.float64, requires_grad=True)
         for k, a in t.items()}
    z = F.conv2d(v["x"], v["w_conv"], v["b_conv"])
    h = F.max_pool2d(torch.relu(z), kernel_size=2, stride=2).flatten(1)
    logits = h @ v["w_linear"] + v["b_linear"]
    loss = F.cross_entropy(logits, torch.tensor(targets, dtype=torch.long))
    loss.backward()
    return (loss.item(), {k: a.grad.detach().numpy() for k, a in v.items()},
            logits.detach().numpy(), str(torch.__version__))


def comparar(seed=42, eps=1e-5, numpy_only=False):
    t, targets = exemplo(seed)
    loss, cache, logits = forward(t, targets)
    manual = backward(t, cache)
    fd, skipped = diferencas_finitas(t, targets, eps)
    lr = .1
    # O input verifica o backward, mas não é um parâmetro treinável.
    t_novo = {k: (v if k == "x" else v - lr * manual[k]) for k, v in t.items()}
    loss_nova, _, _ = forward(t_novo, targets)
    out = {"seed": seed, "dtype": "float64", "eps": eps,
           "python": platform.python_version(), "numpy": np.__version__,
           "plataforma": f"{platform.system()} {platform.machine()}",
           "loss_numpy": loss, "kinks_ignorados": sum(skipped.values()),
           "sgd_um_passo_mesmo_lote": {"lr": lr, "loss_depois": loss_nova},
           "gradientes": {}}
    if not numpy_only:
        loss_t, g_t, logits_t, version = torch_gradientes(t, targets)
        out.update(pytorch=version, loss_pytorch=loss_t,
                   erro_logits_pytorch=float(np.max(np.abs(logits - logits_t))),
                   erro_loss_pytorch=abs(loss - loss_t))
        np.testing.assert_allclose(logits, logits_t, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(loss, loss_t, rtol=1e-11, atol=1e-12)
    for k, g in manual.items():
        base = np.isfinite(fd[k])
        if not base.any():
            raise AssertionError(f"sem coordenadas verificáveis em {k}")
        np.testing.assert_allclose(g[base], fd[k][base], rtol=1e-5, atol=1e-8)
        linha = {"forma": list(g.shape), "total": g.size,
                 "checados_por_diferencas_finitas": int(base.sum()),
                 "erro_max_diferencas_finitas": float(np.max(np.abs(g[base] - fd[k][base])))}
        if not numpy_only:
            np.testing.assert_allclose(g, g_t[k], rtol=1e-11, atol=1e-12)
            linha["erro_max_pytorch"] = float(np.max(np.abs(g - g_t[k])))
        out["gradientes"][k] = linha
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eps", type=float, default=1e-5)
    p.add_argument("--numpy-only", action="store_true")
    p.add_argument("--saida")
    a = p.parse_args()
    if not np.isfinite(a.eps) or a.eps <= 0:
        p.error("--eps precisa ser positivo e finito")
    saida = json.dumps(comparar(a.seed, a.eps, a.numpy_only), indent=2,
                       ensure_ascii=False, allow_nan=False) + "\n"
    if a.saida:
        with open(a.saida, "w", encoding="utf-8") as f:
            f.write(saida)
    print(saida, end="")


if __name__ == "__main__":
    main()
