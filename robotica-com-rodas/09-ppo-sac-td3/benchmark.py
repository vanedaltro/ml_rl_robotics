"""PPO, SAC e TD3 no mesmo carrinho-pêndulo MuJoCo; CPU e uma instância."""
import argparse
import csv
import json
import platform
from pathlib import Path
import sys
import time

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3 as sb3
import torch
from torch import nn
from stable_baselines3.common.noise import NormalActionNoise

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "08-carrinho-pendulo"))
from comum import DT, F_MAX, X_MAX, aplicar, estado, novo, reiniciar

ALGORITHMS = {"PPO": sb3.PPO, "SAC": sb3.SAC, "TD3": sb3.TD3}
TRAIN_SEEDS = (11, 23, 37, 41, 53)
PROFILES = {"nominal": 100_000, "stress": 200_000}
ROLLOUT = 512
DEFAULT_BUDGET = 32768
HORIZON = 500
DEADLINE_NS = 10_000_000


class Cart(gym.Env):
    """Mesmo MJCF do episódio 8; testes novos, sem reutilizar o checkpoint antigo."""
    def __init__(self, profile="nominal", horizon=HORIZON):
        if profile not in PROFILES or horizon < 1:
            raise ValueError("Perfil ou horizonte inválido")
        self.profile, self.horizon = profile, horizon
        self.model, self.data = novo()
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (5,), dtype=np.float32)

    @staticmethod
    def observation(s):
        x, th, dx, dth = s
        return np.array([x / 2, np.sin(th), np.cos(th), dx / 3, dth / 8], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        if self.profile == "stress":
            th = self.np_random.choice([-1, 1]) * self.np_random.uniform(0.75, 1.25)
            x = self.np_random.uniform(-0.40, 0.40)
        else:
            th = self.np_random.uniform(-0.65, 0.65)
            x = self.np_random.uniform(-0.25, 0.25)
        reiniciar(self.model, self.data, th, x)
        return self.observation(estado(self.data)), {"initial_theta_rad": float(th), "initial_x_m": float(x)}

    def step(self, action):
        a = float(np.clip(action[0], -1.0, 1.0))
        force = a * F_MAX
        aplicar(self.model, self.data, force)
        self.steps += 1
        s = estado(self.data)
        x, th, _, dth = s
        invalid = not np.isfinite(s).all()
        terminal = bool(invalid or abs(x) > X_MAX)
        truncated = self.steps >= self.horizon and not terminal
        r = float((1 + np.cos(th))/2 - 0.1*x*x
                  - 0.01*dth*dth*(np.cos(th)>0.9) - 0.001*a*a - 10*terminal)
        return (np.zeros(5, dtype=np.float32) if invalid else self.observation(s),
                -10.0 if invalid else r, terminal, truncated,
                {"force_n": force, "rail_exit": bool(abs(x)>X_MAX), "invalid": invalid,
                 "settled": bool(not invalid and abs(x)<0.2 and abs(th)<0.05)})


def make_model(name, env, seed, budget):
    if budget < ROLLOUT or budget % ROLLOUT:
        raise ValueError(f"Use um múltiplo positivo de {ROLLOUT} interações")
    common = dict(device="cpu", seed=seed, gamma=0.99, learning_rate=3e-4, batch_size=64)
    if name == "PPO":
        return sb3.PPO("MlpPolicy", env, n_steps=ROLLOUT, n_epochs=10,
                       policy_kwargs=dict(net_arch=dict(pi=[64,64], vf=[64,64]), activation_fn=nn.ReLU),
                       **common)
    extras = (dict(ent_coef="auto") if name == "SAC" else
              dict(action_noise=NormalActionNoise(np.zeros(1), 0.1*np.ones(1)), policy_delay=2))
    return ALGORITHMS[name]("MlpPolicy", env, learning_starts=min(1024,budget//2),
                            buffer_size=budget, train_freq=(4,"step"), gradient_steps=1,
                            policy_kwargs=dict(net_arch=[64,64], activation_fn=nn.ReLU),
                            **extras, **common)


def train(name, seed, budget, out):
    env = Cart()
    model = make_model(name, env, seed, budget)
    start = time.perf_counter()
    model.learn(total_timesteps=budget)
    seconds = time.perf_counter() - start
    if model.num_timesteps != budget:
        raise RuntimeError(f"Orçamento inesperado: {model.num_timesteps}")
    stem = out / f"{name}-{seed}"
    model.save(stem)
    meta = {"algorithm":name, "train_seed":seed, "interactions":model.num_timesteps,
            "gradient_updates_reported_by_sb3":int(model._n_updates),
            "training_seconds_concurrent":seconds}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    env.close()
    print(json.dumps(meta), flush=True)


def episode(env, act, seed):
    obs, initial = env.reset(seed=seed)
    total, force2, force_variation, previous, settled = 0., 0., 0., 0., 0
    while True:
        obs, r, terminal, truncated, info = env.step(act(obs))
        total += r
        force = info["force_n"]
        force2 += force**2
        force_variation += abs(force-previous)
        previous = force
        settled = settled + 1 if info["settled"] else 0
        if terminal or truncated:
            break
    return {"eval_seed":seed, **initial, "return":total, "steps":env.steps,
            "rail_exit":int(info["rail_exit"]), "invalid":int(info["invalid"]),
            "settled_last_second":int(truncated and settled>=round(1/DT)),
            "force_rms_n":float(np.sqrt(force2/env.steps)),
            "force_total_variation_n":force_variation}


def latency(actors, count=5000):
    """Mede predict+clip+escala, sem simulação; entrada comum, CPU, batch 1."""
    def call(act, obs):
        a = act(obs)
        return float(np.clip(a[0], -1., 1.)) * F_MAX

    rng = np.random.default_rng(833_101)
    env = Cart()
    observations = [env.reset(seed=int(s))[0] for s in rng.integers(300_000, 900_000, size=256)]
    env.close()
    for act in actors.values():
        for i in range(256):
            call(act, observations[i])
    elapsed = {key: [] for key in actors}
    for offset in range(0,count,100):
        keys = list(actors)
        for i in rng.permutation(len(keys)):
            key = keys[int(i)]
            act = actors[key]
            times = elapsed[key]
            for j in range(offset, min(offset+100,count)):
                obs = observations[j % len(observations)]
                t0 = time.perf_counter_ns()
                call(act, obs)
                times.append(time.perf_counter_ns() - t0)
    return elapsed


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(out, seeds, episodes, count, methods=tuple(ALGORITHMS)):
    rows, timings, raw = [], [], []
    actors, metadata = {}, []
    for algo in methods:
        for seed in seeds:
            stem = out / f"{algo}-{seed}"
            meta = json.loads(stem.with_suffix(".json").read_text())
            model = ALGORITHMS[algo].load(stem, device="cpu")
            actors[(algo,seed)] = lambda obs, m=model: m.predict(obs, deterministic=True)[0]
            metadata.append(meta)
    if len({m["interactions"] for m in metadata}) != 1:
        raise ValueError("Os checkpoints não têm o mesmo orçamento")
    # Mesmo par de condições iniciais para os três modelos e todas as sementes.
    for profile, first_seed in PROFILES.items():
        env = Cart(profile)
        for k, act in actors.items():
            for seed in range(first_seed, first_seed + episodes):
                rows.append(dict(algorithm=k[0], train_seed=k[1], profile=profile, **episode(env,act,seed)))
        env.close()
    for (algo,seed), t in latency(actors,count).items():
        p50,p95,p99 = np.percentile(t,[50,95,99])/1000
        timings.append(dict(algorithm=algo, train_seed=seed, n=len(t), p50_us=p50, p95_us=p95,
                            p99_us=p99, max_us=max(t)/1000, over_10ms=sum(v>DEADLINE_NS for v in t)))
        raw.extend(dict(algorithm=algo,train_seed=seed,sample=i,latency_ns=v) for i,v in enumerate(t))
    write_csv(out/"episodes.csv",rows)
    write_csv(out/"latency.csv",timings)
    write_csv(out/"latency-raw.csv",raw)
    (out/"protocol.json").write_text(json.dumps(dict(
        platform=platform.platform(), python=platform.python_version(), gymnasium=gym.__version__,
        mujoco=mujoco.__version__, pytorch=torch.__version__, sb3=sb3.__version__, numpy=np.__version__,
        dt_s=DT, episode_step_limit=HORIZON, episodes_per_profile_and_checkpoint=episodes,
        latency_samples_per_checkpoint=count, torch_threads=torch.get_num_threads(),
        evaluation_seed_starts=PROFILES, training=metadata),indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train","eval"])
    p.add_argument("--algorithm", choices=[*ALGORITHMS,"all"], default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--latency-samples", type=int, default=5000)
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    if (args.episodes < 1 or args.episodes > 100_000 or args.latency_samples < 1
        or len(set(args.seeds)) != len(args.seeds) or any(not 0<=s<100_000 for s in args.seeds)):
        p.error("Use sementes distintas de 0 a 99999 e contagens positivas dentro dos limites")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    methods = tuple(ALGORITHMS) if args.algorithm=="all" else (args.algorithm,)
    if args.mode=="train":
        for algorithm in methods:
            for seed in args.seeds:
                train(algorithm,seed,args.budget,args.out)
    else:
        evaluate(args.out,args.seeds,args.episodes,args.latency_samples,methods)


if __name__ == "__main__":
    main()
