"""PPO contínuo didático em PyTorch. Exemplo padrão: InvertedPendulum-v5."""
import argparse
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def gae(reward, value, next_value, terminated, truncated, gamma=0.99, lam=0.95):
    """Arrays [tempo, mundo]. Faz bootstrap de truncamento, sem misturar episódios."""
    delta = reward + gamma * (~terminated) * next_value - value
    episode_end = terminated | truncated
    adv = torch.empty_like(delta)
    acc = torch.zeros_like(delta[0])
    for t in range(len(delta) - 1, -1, -1):
        acc = delta[t] + gamma * lam * (~episode_end[t]) * acc
        adv[t] = acc
    return adv, adv + value


def clipped_surrogate(ratio, adv, eps=0.2):
    return torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, low, high):
        super().__init__()
        a = len(low)
        self.actor = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64),
                                   nn.Tanh(), nn.Linear(64, a))
        self.critic = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64),
                                    nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.full((a,), -0.5))
        self.register_buffer("center", torch.as_tensor((high + low) / 2))
        self.register_buffer("scale", torch.as_tensor((high - low) / 2))
        for net in (self.actor, self.critic):
            for layer in (net[0], net[2], net[4]):
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.orthogonal_(self.critic[-1].weight, 1)

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.clamp(-5, 2).exp())

    def action(self, z):
        return self.center + self.scale * z.tanh()

    def log_prob(self, dist, z):
        # log(1 - tanh(z)^2), evitando log(0) perto da saturação.
        jac = 2 * (math.log(2) - z - F.softplus(-2 * z))
        return (dist.log_prob(z) - jac - self.scale.log()).sum(-1)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def montar(nome, horizon):
    if nome == "WheelBiped-v0":
        # Modelo didático compartilhado, apenas para conferir as interfaces.
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "base"))
        from wheel_env import make_env
        return make_env(max_episode_steps=horizon)
    return gym.make(nome, max_episode_steps=horizon)


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


@torch.no_grad()
def coletar(envs, obs, agent, n):
    rows = []
    for _ in range(n):
        x = tensor(obs)
        dist = agent.dist(x)
        z = dist.sample()
        trans = [env.step(a) for env, a in zip(envs, agent.action(z).numpy())]
        final, r, term, trunc, _ = zip(*trans)
        rows.append((x, z, agent.log_prob(dist, z), agent.value(x), agent.value(tensor(final)),
                     tensor(r), torch.tensor(term), torch.tensor(trunc)))
        # Guarda observações finais primeiro, só depois faz reset.
        obs = [env.reset()[0] if t or u else s for env, s, t, u in zip(envs, final, term, trunc)]
    x, z, logp, val, next_val, r, term, trunc = map(torch.stack, zip(*rows))
    adv, target = gae(r, val, next_val, term, trunc)
    return obs, (x.flatten(0, 1), z.flatten(0, 1), logp.flatten(), adv.flatten(), target.flatten())


def otimizar(agent, opt, batch, epochs=6, minibatch=256):
    x, z, old, adv, target = batch
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    logs = []
    for _ in range(epochs):
        for ids in torch.randperm(len(x)).split(minibatch):
            dist = agent.dist(x[ids])
            log_ratio = agent.log_prob(dist, z[ids]) - old[ids]
            ratio = log_ratio.exp()
            policy = clipped_surrogate(ratio, adv[ids]).mean()
            value = F.mse_loss(agent.value(x[ids]), target[ids])
            loss = -policy + 0.5 * value
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                logs.append([(ratio - 1 - log_ratio).mean().item(),
                             ((ratio - 1).abs() > 0.2).float().mean().item(),
                             value.item()])
    return dict(zip(("kl_aprox", "clipfrac", "value_mse"), np.mean(logs, axis=0).tolist()))


@torch.no_grad()
def avaliar(nome, horizon, agent, seeds):
    env = montar(nome, horizon)
    scores = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            env.action_space.seed(seed)
            total = 0.0
            for n in range(1, horizon + 1):
                if agent is None:
                    action = env.action_space.sample()
                else:
                    action = agent.action(agent.actor(tensor(obs))).numpy()
                obs, r, terminated, truncated, _ = env.step(action)
                total += float(r)
                if terminated or truncated:
                    break
            scores.append((total, n, int(terminated), int(truncated)))
    finally:
        env.close()
    result = np.asarray(scores)
    return dict(retorno=float(result[:, 0].mean()), retorno_std=float(result[:, 0].std()),
                duracao=float(result[:, 1].mean()), terminais=int(result[:, 2].sum()),
                truncados=int(result[:, 3].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="InvertedPendulum-v5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=45)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--eval-seed", type=int, default=100042)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if min(args.updates, args.worlds, args.rollout, args.horizon, args.eval_episodes) < 1:
        parser.error("contagens e horizonte devem ser positivos")
    if min(args.seed, args.eval_seed) < 0:
        parser.error("sementes devem ser não negativas")
    if args.seed < args.eval_seed + args.eval_episodes and args.eval_seed < args.seed + args.worlds:
        parser.error("use conjuntos disjuntos de sementes de treino e avaliação")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    envs = [montar(args.env, args.horizon) for _ in range(args.worlds)]
    try:
        obs = [env.reset(seed=args.seed + i)[0] for i, env in enumerate(envs)]
        sp = envs[0].action_space
        if (not isinstance(sp, gym.spaces.Box) or len(sp.shape) != 1
                or np.asarray(obs[0]).ndim != 1
                or not np.isfinite([sp.low, sp.high]).all() or np.any(sp.high <= sp.low)):
            parser.error("este laboratório requer observação plana e Box de ação com limites finitos")
        agent = ActorCritic(len(obs[0]), sp.low.astype(np.float32), sp.high.astype(np.float32))
        opt = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)
        for _ in range(args.updates):
            obs, batch = coletar(envs, obs, agent, args.rollout)
            final_logs = otimizar(agent, opt, batch)
    finally:
        for env in envs:
            env.close()
    seeds = list(range(args.eval_seed, args.eval_seed + args.eval_episodes))
    out = dict(env=args.env, seed=args.seed, eval_seeds=seeds, horizon=args.horizon,
               interacoes=args.updates * args.worlds * args.rollout,
               aleatorio=avaliar(args.env, args.horizon, None, seeds),
               ppo=avaliar(args.env, args.horizon, agent, seeds), ultima_atualizacao=final_logs)
    report = json.dumps(out, ensure_ascii=False, indent=2)
    print(report, flush=True)
    if args.json:
        args.json.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
