from collections import deque

import gymnasium as gym
import numpy as np
import torch


class PixelWrapper(gym.Wrapper):
    """
    Wrapper for pixel observations. Compatible with DMControl environments.
    """

    def __init__(self, cfg, env, num_frames=3, render_size=64):
        super().__init__(env)
        self.cfg = cfg
        self.env = env
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(num_frames * 3, render_size, render_size),
            dtype=np.uint8,
        )
        self._frames = deque([], maxlen=num_frames)
        self._render_size = render_size

    def _get_obs(self):
        try:
            # 兼容旧版 Gym 语法
            frame = self.env.render(
                mode='rgb_array', width=self._render_size, height=self._render_size
            )
        except TypeError:
            # 兼容新版 Gymnasium
            frame = self.env.render()
            if frame is not None and (frame.shape[0] != self._render_size or frame.shape[1] != self._render_size):
                import cv2
                frame = cv2.resize(frame, (self._render_size, self._render_size), interpolation=cv2.INTER_AREA)

        # 把通道放到最前面 (C, H, W)
        frame = frame.transpose(2, 0, 1)
        self._frames.append(frame)
        
        # 将多帧画面在通道维度进行拼接，并直接转换为 PyTorch Tensor (Float) 返回
        import numpy as np
        import torch
        obs_array = np.concatenate(list(self._frames), axis=0)
        
        # 核心改动：用 torch.tensor 包装，匹配 agent 的输入要求
        return torch.tensor(obs_array, dtype=torch.float32)

    def reset(self):
        self.env.reset()
        for _ in range(self._frames.maxlen):
            obs = self._get_obs()
        return obs, {}

    def step(self, action):
        _, reward, done, truncated, info = self.env.step(action)
        return self._get_obs(), reward, done, truncated, info
