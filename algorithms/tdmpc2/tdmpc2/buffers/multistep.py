"""Native TD windows with complete-context masks for auxiliary consistency."""
from copy import deepcopy
import torch
from tdmpc2.buffers.replay import Buffer as BaseBuffer


class Buffer(BaseBuffer):
    sampling_semantics = "native_td_complete_h_aux_v1"

    def __init__(self, cfg):
        sampling = deepcopy(cfg)
        self.native_steps = int(cfg.horizon)
        self.consistency_horizon = int(cfg.get("consistency_horizon", 5))
        if self.native_steps < 1 or self.consistency_horizon < 1:
            raise ValueError("Training and consistency horizons must be positive")
        if int(cfg.get("train_horizon", self.native_steps)) != self.native_steps:
            raise ValueError("The native training window must match the baseline horizon")
        self.consistency_positions = 1
        self.sample_steps = max(self.native_steps, self.consistency_horizon)
        sampling.horizon = self.sample_steps
        super().__init__(sampling)
        self._minimum_episode_horizon = self.native_steps
        # SliceSampler draws the native TD window, including episode-ending transitions.
        self._batch_size = cfg.batch_size * (self.native_steps + 1)

    def _sample_context(self, include_termination=False):
        raw, info = self._buffer.sample(return_info=True)
        native = raw.view(-1, self.native_steps + 1).permute(1, 0)
        if self.sample_steps == self.native_steps:
            return tuple(self._prepare_batch(native, include_termination)), None
        indices = info["index"]
        if isinstance(indices, tuple):
            if len(indices) != 1:
                raise ValueError("Expected a one-dimensional replay storage")
            indices = indices[0]
        roots = indices.view(-1, self.native_steps + 1)[:, 0]
        storage = self._buffer._storage
        index = (roots.unsqueeze(0) + torch.arange(
            self.sample_steps + 1, device=roots.device).unsqueeze(1)) % len(storage)
        context = storage.get(index).clone()
        episodes = context["episode"].reshape(self.sample_steps + 1, -1)
        same_episode = (episodes == episodes[:1]).cumprod(0).bool()
        valid = torch.stack([
            same_episode[t:t + self.consistency_horizon + 1].all(0)
            for t in range(self.consistency_positions)
        ])
        # Placeholder rows beyond an episode are never auxiliary supervision.
        # Make their tensors finite so masked calculations cannot produce 0*NaN.
        for key in context.keys(True, True):
            value = context[key]
            first = key[0] if isinstance(key, tuple) else key
            if first in ("obs", "task"):
                fallback = value[self.native_steps].unsqueeze(0).expand_as(value)
            else:
                fallback = torch.zeros_like(value)
            condition = same_episode.reshape(
                *same_episode.shape, *([1] * (value.ndim - same_episode.ndim)))
            context.set(key, torch.where(condition, value, fallback))
        prepared = tuple(self._prepare_batch(context, include_termination))
        return prepared, valid.to(self._device, non_blocking=True)

    def sample(self, include_termination=False):
        prepared, _ = self._sample_context(include_termination)
        return prepared

    def sample_with_consistency(self):
        prepared, valid = self._sample_context()
        return (*prepared, valid)
