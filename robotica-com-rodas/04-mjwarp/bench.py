"""Bancada de paridade MuJoCo/MJWarp e vazão de passos de física."""
import argparse
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

XML = Path(__file__).with_name("bancada.xml")


def carregar(xml=XML):
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def controles(m, nworld, seed=42):
    """Um controle constante por mundo, dentro dos limites do MJCF."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.4, 0.4, (nworld, m.nu)).astype(np.float32)
    lim = m.actuator_ctrllimited.astype(bool)
    if lim.any():
        lo, hi = m.actuator_ctrlrange[lim].T
        a[:, lim] = (lo + hi) / 2 + a[:, lim] * (hi - lo)
    return a


def cpu(m, ctrl, steps):
    lote = [mujoco.MjData(m) for _ in ctrl]
    for d, a in zip(lote, ctrl):
        d.ctrl[:] = a
        mujoco.mj_forward(m, d)
    return lote, trace_cpu(m, lote, steps)


def trace_cpu(m, lote, steps):
    tr = []
    for _ in range(steps):
        for d in lote:
            mujoco.mj_step(m, d)
        tr.append(np.stack([np.r_[d.qpos, d.qvel] for d in lote]))
    return np.asarray(tr)


def gpu(m, d, ctrl, steps, verify, device, atol, nconmax, njmax):
    try:
        import mujoco_warp as mjw
        import warp as wp
    except ImportError as exc:
        raise SystemExit("Backend opcional ausente: instale mujoco-warp na máquina CUDA.") from exc

    wp.init()
    if not wp.is_cuda_available():
        raise SystemExit("CUDA indisponível; use --backend cpu para a referência.")
    with wp.ScopedDevice(device):
        wm = mjw.put_model(m)
        wd = mjw.put_data(m, d, nworld=len(ctrl), nconmax=nconmax, njmax=njmax)
        wd.ctrl.assign(ctrl)
        tr = []
        for _ in range(verify):
            mjw.step(wm, wd)
            tr.append(np.concatenate((wd.qpos.numpy(), wd.qvel.numpy()), axis=1))
            if hasattr(wd, "overflow") and np.any(wd.overflow.numpy()):
                raise RuntimeError("Overflow de contatos/restrições durante a validação.")
        _, ref = cpu(m, ctrl, verify)
        actual = np.asarray(tr)
        err = np.max(np.abs(ref - actual))
        print(f"regressão CPU/CUDA ({verify} passos): erro abs. máximo={err:.6g}")
        np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=atol)
        wp.synchronize()
        t = perf_counter()
        for _ in range(steps):
            mjw.step(wm, wd)
        wp.synchronize()
        elapsed = perf_counter() - t
        if hasattr(wd, "overflow") and np.any(wd.overflow.numpy()):
            raise RuntimeError("Overflow de contatos/restrições; reduza o lote ou configure buffers.")
    return elapsed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xml", type=Path, default=XML)
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--verify", type=int, default=20)
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--nconmax", type=int)
    p.add_argument("--njmax", type=int)
    a = p.parse_args()
    if min(a.worlds, a.steps, a.verify) < 1 or not np.isfinite(a.atol) or a.atol < 0:
        p.error("worlds, steps e verify devem ser positivos; atol deve ser não negativo.")
    if any(x is not None and x < 1 for x in (a.nconmax, a.njmax)):
        p.error("capacidades de buffer devem ser positivas")
    m, d = carregar(a.xml)
    if not m.nu:
        p.error("o modelo precisa de ao menos um atuador")
    ctrl = controles(m, a.worlds)
    if a.backend == "cuda":
        elapsed = gpu(m, d, ctrl, a.steps, a.verify, a.device, a.atol, a.nconmax, a.njmax)
    else:
        lote, tr = cpu(m, ctrl, a.verify)
        if not np.isfinite(tr).all():
            raise FloatingPointError("estado não finito na validação")
        t = perf_counter()
        for _ in range(a.steps):
            for ds in lote:
                mujoco.mj_step(m, ds)
        elapsed = perf_counter() - t
    total = a.worlds * a.steps
    print(f"{a.backend}: {a.worlds} mundos × {a.steps} passos = {total} passos de física")
    print(f"tempo={elapsed:.6f} s; vazão={total / elapsed:,.0f} passos de física/s")


if __name__ == "__main__":
    main()
