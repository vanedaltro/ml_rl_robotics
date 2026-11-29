"""Verifica o ambiente e mostra queda vs. limite em cenários separados."""
import json
import warnings

import numpy as np
from gymnasium.utils.env_checker import check_env

from wheel_env import WheelBipedEnv, make_env


def example(pitch, horizon):
    env = make_env(max_episode_steps=horizon)
    try:
        obs, info = env.reset(seed=42, options={"command": [0, 0], "pitch": pitch})
        action = np.zeros(6, dtype=np.float32)
        reward_total = 0.0
        for step in range(1, horizon + 1):
            obs, reward, terminated, truncated, info = env.step(action)
            reward_total += reward
            if terminated or truncated:
                break
        return {"obs_shape": list(obs.shape), "action_shape": list(action.shape),
                "passos": step, "tempo_s": round(info["time_s"], 6), "terminated": terminated,
                "truncated": truncated, "retorno": round(reward_total, 6),
                "termos_ultimo_passo": info["reward_terms"]}
    finally:
        env.close()


def main():
    raw = WheelBipedEnv()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".* A Box observation space .*infinity.*")
            check_env(raw, skip_render_check=True)
    finally:
        raw.close()
    print(json.dumps({"check_env": "ok", "horizonte": example(0, 5),
                      "queda": example(0.25, 100)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
