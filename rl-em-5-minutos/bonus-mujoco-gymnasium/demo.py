"""Do estado nativo do MuJoCo ao contrato reset/step do Gymnasium."""
import argparse
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from slider import MODEL, make_slider


def native_demo():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    data.ctrl[0] = 0.25
    for _ in range(50):
        mujoco.mj_step(model, data)
    return float(data.time), float(data.qpos[0])


def pd_policy(observation):
    position, velocity, target = observation
    return np.array([np.clip(5 * (target - position) - 3 * velocity, -1, 1)],
                    dtype=np.float32)


def rollout(env, policy, seed):
    observation, _ = env.reset(seed=seed)
    total = 0.0
    steps = 0
    while True:
        observation, reward, terminated, truncated, info = env.step(policy(observation))
        total += float(reward)
        steps += 1
        if terminated or truncated:
            return {"return": total, "steps": steps, "terminated": terminated,
                    "truncated": truncated, "success": info.get("success")}


def run(env_id, seed, horizon, video=None):
    if env_id == "Slider":
        if video:
            raise ValueError("gravação está disponível só nos ambientes prontos")
        env = make_slider(horizon)
        policy = pd_policy
    else:
        env = gym.make(env_id, max_episode_steps=horizon,
                       render_mode="rgb_array" if video else None)
        env.action_space.seed(seed)
        policy = lambda _: env.action_space.sample()
    try:
        if video:
            env = gym.wrappers.RecordVideo(env, video_folder=str(video),
                                           episode_trigger=lambda i: i == 0)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        print(f"Observação: {env.observation_space} | Ação: {env.action_space}")
        print(rollout(env, policy, seed))
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", default="Hopper-v5",
                   choices=("Hopper-v5", "InvertedPendulum-v5", "Slider"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--video", type=Path)
    a = p.parse_args()
    if a.horizon < 1:
        p.error("--horizon deve ser positivo")
    time, position = native_demo()
    print(f"MuJoCo direto: t={time:.3f} s, posição={position:.4f}")
    run(a.env, a.seed, a.horizon, a.video)


if __name__ == "__main__":
    main()
