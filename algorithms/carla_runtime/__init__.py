"""Gymnasium interface for the Highway and Ghost Pedestrian CARLA tasks."""
import os
from collections import deque

import gymnasium as gym
import numpy as np

from .carla_bridge import CarlaBridge

TASKS = ("carla_highway", "carla_ghost_pedestrian")


class CarlaEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(self, task, seed=0, channels_last=False, evaluation=False, render_mode=None):
        if task not in TASKS:
            raise ValueError(f"Unknown CARLA task {task!r}; expected one of {TASKS}")
        self.task = task
        self._seed = seed
        self._channels_last = channels_last
        self._evaluation = evaluation
        self._bridge = None
        self.camera_count = 1
        self.frame_stack = 3
        self._frames = deque(maxlen=self.frame_stack)
        self._driving_distance = 0.0
        self.render_mode = render_mode
        self.max_episode_steps = 250
        self.action_repeat = 4
        shape = (64, 64, 9) if channels_last else (9, 64, 64)
        self.observation_space = gym.spaces.Box(0, 255, shape, dtype=np.uint8)
        self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.action_space.seed(seed)

    def _observation(self, pixels, reset=False):
        pixels = np.asarray(pixels, dtype=np.uint8)
        if pixels.shape != (64, 64, 3):
            raise ValueError("Expected one RGB camera frame of shape (64, 64, 3).")
        if reset:
            self._frames.clear()
            for _ in range(self.frame_stack):
                self._frames.append(pixels.copy())
        else:
            self._frames.append(pixels.copy())
        if len(self._frames) != self.frame_stack:
            raise RuntimeError("Reset the CARLA environment before stepping.")
        stacked = np.concatenate(tuple(self._frames), axis=-1)
        return stacked if self._channels_last else np.ascontiguousarray(stacked.transpose(2, 0, 1))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._bridge is None:
            train_port = int(os.environ.get("CARLA_PORT", 2000))
            if self._evaluation:
                port = int(os.environ.get("CARLA_EVAL_PORT", train_port + 200))
                if abs(port - train_port) < 2:
                    raise ValueError("Train and evaluation must use separate CARLA servers and streaming ports.")
            else:
                port = train_port
            traffic_key = "CARLA_EVAL_TRAFFIC_PORT" if self._evaluation else "CARLA_TRAFFIC_PORT"
            self._bridge = CarlaBridge(
                self.task.removeprefix("carla_"), self._seed if seed is None else seed,
                port=port, traffic_port=int(os.environ.get(traffic_key, port + 100)),
                max_steps=self.max_episode_steps,
            )
        pixels, info = self._bridge.reset(seed=seed)
        self._driving_distance = 0.0
        return self._observation(pixels, reset=True), info

    def step(self, action):
        pixels, info = self._bridge.step(action)
        reward = info.pop("reward")
        terminated = info.pop("terminated")
        truncated = info.pop("truncated")
        self._driving_distance += info["distance"]
        if terminated or truncated:
            info["driving_distance"] = self._driving_distance
        info["success"] = float(truncated and not info["episode_collision"])
        info["success_subtasks"] = 0.
        return self._observation(pixels), reward, terminated, truncated, info

    def render(self):
        return None if self._bridge is None else self._bridge.render()

    def close(self):
        self._frames.clear()
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None
