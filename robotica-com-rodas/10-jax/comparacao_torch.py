"""A mesma regressão, usando as transformações funcionais do PyTorch."""
import torch
from torch.func import grad, vmap


def loss_pontual(w, x, y):
    return (w * x - y) ** 2


gradientes_por_exemplo = vmap(grad(loss_pontual), in_dims=(None, 0, 0))


def regressao_ml():
    x = torch.tensor([-2., -1., 0., 1., 2.])
    y = 3. * x
    w = torch.tensor(0.)
    for _ in range(30):
        w = w - 0.1 * gradientes_por_exemplo(w, x, y).mean()
    return w, gradientes_por_exemplo(torch.tensor(0.), x, y)


if __name__ == "__main__":
    w, g = regressao_ml()
    print(f"Peso ajustado: {w.item():.6f}; gradientes em zero: {g.tolist()}")
