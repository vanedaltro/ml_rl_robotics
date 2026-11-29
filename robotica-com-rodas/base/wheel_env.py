"""Um mundo Gymnasium, com observação baseada em sensores e ação contínua."""
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.spaces import Box

from wheel_biped import CONTROL_DT, SUBSTEPS, apply_action, load_model, observe, reset_model

ENV_ID = "WheelBiped-v0"
HORIZON = 1000
FALL_TILT = 0.8
FALL_HEIGHT = 0.15


class WheelBipedEnv(gym.Env):
    """Robô didático; sem interface com hardware e sem renderizador."""

    metadata = {"render_modes": [], "render_fps": 50}

    def __init__(self):
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self.observation_space = Box(-np.inf, np.inf, shape=(24,), dtype=np.float32)
        self.action_space = Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.command = np.zeros(2, dtype=np.float32)
        self.last_action = np.zeros(6, dtype=np.float32)

    def _obs(self):
        return observe(self.model, self.data, self.command, self.last_action)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        command = options.get("command", None)
        pitch = float(options.get("pitch", 0.0))
        if not np.isfinite(pitch):
            raise ValueError("A inclinação inicial precisa ser finita.")
        if command is None:
            command = self.np_random.uniform(-1.0, 1.0, size=2)
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (2,) or not np.isfinite(command).all() or np.any(np.abs(command) > 1):
            raise ValueError("O comando precisa ter dois valores finitos entre -1 e 1.")
        self.command = command.copy()
        self.last_action.fill(0)
        reset_model(self.model, self.data, pitch=pitch)
        return self._obs(), {"time_s": float(self.data.time), "command": self.command.copy()}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Use seis ações normalizadas em [-1, 1].")
        apply_action(self.model, self.data, action)
        previous_action = self.last_action.copy()
        self.last_action[:] = action
        obs = self._obs()
        tilt = np.arccos(np.clip(-obs[2], -1.0, 1.0))
        fallen = bool(tilt > FALL_TILT or self.data.qpos[2] < FALL_HEIGHT)
        # Velocidade linear e torque são sinais privilegiados da função de recompensa,
        # não entradas da política. A velocidade linear é no eixo x do mundo.
        velocity_error = float(self.data.qvel[0] - self.command[0])
        yaw_error = float(obs[5] - self.command[1])
        height_error = float(self.data.qpos[2] - 0.35)
        terms = {
            "em_pe": float(np.exp(-np.dot(obs[:2], obs[:2]) / 0.05)),
            "velocidade": float(1.5 * np.exp(-velocity_error**2 / 0.25)),
            "giro": float(0.8 * np.exp(-yaw_error**2 / 0.25)),
            "altura": -100.0 * height_error**2,
            "torque": -2e-4 * float(np.dot(self.data.actuator_force, self.data.actuator_force)),
            "suavidade": -0.01 * float(np.sum((action - previous_action) ** 2)),
            "queda": -10.0 if fallen else 0.0,
        }
        info = {"time_s": float(self.data.time), "command": self.command.copy(),
                "reward_terms": terms, "tilt_rad": float(tilt)}
        return obs, sum(terms.values()), fallen, False, info


if ENV_ID not in gym.registry:
    gym.register(ENV_ID, entry_point="wheel_env:WheelBipedEnv", max_episode_steps=HORIZON)


def make_env(max_episode_steps=None):
    """O wrapper TimeLimit cuida do truncamento, separado da queda."""
    return gym.make(ENV_ID, max_episode_steps=max_episode_steps)
