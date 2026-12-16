"""Paper Eqs. (10)-(20), with time on axis 0 and scale on axis -1."""
import torch


def finite_targets(values, rewards, discounts, horizon, continuation=None):
    """values [T+1,...,S], rewards/continuation [T,...]; shorten H at rollout end.

    continuation is zero after an actual terminal transition. At a time limit,
    callers must supply the bootstrap value of the final observation.
    """
    count = rewards.shape[0]
    horizon = min(int(horizon), count)
    if horizon < 1 or values.shape[0] != count + 1:
        raise ValueError('Expected H>=1 and T+1 value states for T rewards')
    gammas = torch.as_tensor(discounts, device=values.device, dtype=values.dtype)
    returns = torch.zeros_like(values[:-1])
    alive = torch.ones_like(rewards)
    continuation = torch.ones_like(rewards) if continuation is None else continuation
    for j in range(horizon):
        valid = count - j
        returns[:valid] = returns[:valid] + alive[:valid, ..., None] * rewards[j:, ..., None] * gammas**j
        alive = torch.cat((alive[:valid] * continuation[j:], alive[valid:]), dim=0)
    steps = torch.arange(count, device=values.device)
    lengths = (count - steps).clamp(max=horizon)
    tails = values[steps + lengths]
    powers = gammas**lengths.view(count, *([1] * (values.ndim - 2)), 1)
    return returns + alive[..., None] * powers * tails


def consistency_error(values, targets):
    """Per-state, per-scale squared residual discrepancy; base probe is one."""
    delta = values[..., 1:] - values[..., :-1]
    target_delta = targets[..., 1:] - targets[..., :-1]
    error = (delta - target_delta).square()
    return torch.cat((torch.zeros_like(values[..., :1]), error), dim=-1)


def dual_gate(error, attention, scale=None):
    probe = 1.0 / (1.0 + error) if scale is None else scale / (scale + error)
    combined = torch.minimum(probe, attention)
    combined = torch.cat((torch.ones_like(combined[..., :1]), combined[..., 1:]), dim=-1)
    return torch.cummin(combined, dim=-1).values


def fuse(values, alphas):
    residuals = torch.cat((values[..., :1], values[..., 1:] - values[..., :-1]), dim=-1)
    return (alphas * residuals).sum(dim=-1)
