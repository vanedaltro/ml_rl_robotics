"""Treino PPO em CPU e avaliação em sementes não usadas pelo treino."""
import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from demo import rollout


def evaluate(model, env_id, seeds, horizon):
    env = gym.make(env_id, max_episode_steps=horizon)
    try:
        episodes = []
        for seed in seeds:
            env.action_space.seed(seed)
            if model is None:
                policy = lambda _: env.action_space.sample()
            else:
                policy = lambda obs: model.predict(obs, deterministic=True)[0]
            episodes.append(rollout(env, policy, seed))
        values = [row["return"] for row in episodes]
        return {"return_mean": mean(values), "return_std": pstdev(values),
                "steps_mean": mean(row["steps"] for row in episodes),
                "terminated": sum(row["terminated"] for row in episodes),
                "truncated": sum(row["truncated"] for row in episodes),
                "episodes": episodes}
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", default="InvertedPendulum-v5",
                   choices=("InvertedPendulum-v5", "Hopper-v5"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=30_000)
    p.add_argument("--actors", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=100_042,
                   help="primeira semente da avaliação; mantenha-a fixa nas comparações")
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--out", type=Path, default=Path("runs/policy"))
    a = p.parse_args()
    if min(a.steps, a.actors, a.eval_episodes, a.horizon) < 1 or a.seed < 0:
        p.error("use contagens positivas e semente não negativa")
    eval_end = a.eval_seed + a.eval_episodes
    if a.eval_seed < 0 or (a.eval_seed < a.seed + a.actors and a.seed < eval_end):
        p.error("use sementes de avaliação não negativas e distintas das de treino")
    torch.set_num_threads(1)
    train = make_vec_env(a.env, n_envs=a.actors, seed=a.seed,
                         env_kwargs={"max_episode_steps": a.horizon})
    try:
        model = PPO("MlpPolicy", train, n_steps=256, batch_size=64,
                    seed=a.seed, device="cpu", verbose=0)
        model.learn(total_timesteps=a.steps)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(a.out))
        actual_steps = model.num_timesteps
    finally:
        train.close()
    # Recarrega o checkpoint local. Não carregue arquivos zip de fontes estranhas.
    loaded = PPO.load(str(a.out), device="cpu")
    seeds = list(range(a.eval_seed, eval_end))
    result = {"env": a.env, "train_seed": a.seed, "requested_steps": a.steps,
              "actual_steps": actual_steps, "horizon": a.horizon, "eval_seeds": seeds,
              "random": evaluate(None, a.env, seeds, a.horizon),
              "ppo": evaluate(loaded, a.env, seeds, a.horizon)}
    a.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    for tag in ("random", "ppo"):
        stats = {key: val for key, val in result[tag].items() if key != "episodes"}
        print(tag, stats)
    print(f"{actual_steps} passos; checkpoint e JSON: {a.out}")


if __name__ == "__main__":
    main()
