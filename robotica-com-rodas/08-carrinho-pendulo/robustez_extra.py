"""Avalia somente robustez, a partir de +15 graus e sem reajustar o controlador após a perturbação."""
import argparse
import torch
from comparar import executar


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--amostras", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(2)
    resultado = executar([], 8, args.amostras, 60, args.seed)
    for nome, itens in resultado["controladores"].items():
        print(nome, {caso: "ok" if x["sucesso"] else "falha"
                     for caso, x in itens["robustez"].items()})


if __name__ == "__main__":
    main()
