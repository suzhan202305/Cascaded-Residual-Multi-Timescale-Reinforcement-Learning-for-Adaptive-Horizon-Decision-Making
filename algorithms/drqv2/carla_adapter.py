"""Translate CARLA transitions to the DrQ-v2 replay format."""
import dm_env
from dm_env import specs
import numpy as np

from carla_runtime import CarlaEnv
from dmc import ExtendedTimeStep


class CarlaTimeSteps(dm_env.Environment):
    def __init__(self, task, seed, evaluation=False):
        self.env = CarlaEnv(task, seed=seed, evaluation=evaluation)
        self._reset_next = True
        self.info = {}

    def observation_spec(self):
        return specs.Array(self.env.observation_space.shape, np.uint8, name="observation")

    def action_spec(self):
        return specs.BoundedArray((2,), np.float32, -1., 1., name="action")

    def reset(self):
        observation, self.info = self.env.reset()
        self._reset_next = False
        return ExtendedTimeStep(dm_env.StepType.FIRST, 0., 1., observation, np.zeros(2, np.float32))

    def step(self, action):
        if self._reset_next:
            return self.reset()
        observation, reward, terminated, truncated, self.info = self.env.step(action)
        self._reset_next = terminated or truncated
        step_type = dm_env.StepType.LAST if self._reset_next else dm_env.StepType.MID
        return ExtendedTimeStep(step_type, reward, float(not terminated), observation, action)

    def close(self):
        self.env.close()
