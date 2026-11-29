"""Um ambiente Gymnasium em cima de um modelo MJCF já incluído."""
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

MODEL = Path(__file__).with_name("slider.xml")


class SliderEnv(gym.Env):
    """Leva um carrinho pela guia a um alvo sorteado no reset."""

    metadata = {"render_modes": []}
    substeps = 4

    def __init__(self):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(3,), dtype=np.float32
        )
        self.target = 0.0
        self._active = False

    @property
    def dt(self):
        return self.substeps * float(self.model.opt.timestep)

    def _obs(self):
        return np.array([self.data.qpos[0], self.data.qvel[0], self.target],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = self.np_random.uniform(-0.15, 0.15)
        self.target = float(self.np_random.choice([-1.0, 1.0])
                            * self.np_random.uniform(0.35, 1.0))
        mujoco.mj_forward(self.model, self.data)
        self._active = True
        return self._obs(), {"target": self.target}

    def step(self, action):
        if not self._active:
            raise RuntimeError("chame reset() antes de iniciar outro episódio")
        a = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(a):
            raise ValueError("ação deve ter shape (1,), ser finita e estar em [-1, 1]")
        self.data.ctrl[:] = a
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        position, velocity = self.data.qpos[0], self.data.qvel[0]
        error = abs(self.target - position)
        success = bool(error < 0.035 and abs(velocity) < 0.08)
        failed = bool(abs(position) > 1.40)
        reward = -error - 0.02 * abs(velocity) - 0.01 * float(a[0]) ** 2
        reward += 1.0 if success else -1.0 if failed else 0.0
        terminated = success or failed
        self._active = not terminated
        return self._obs(), float(reward), terminated, False, {
            "error": float(error), "success": success, "rail_limit": failed,
        }


def make_slider(max_episode_steps=150):
    return gym.wrappers.TimeLimit(SliderEnv(), max_episode_steps=max_episode_steps)
