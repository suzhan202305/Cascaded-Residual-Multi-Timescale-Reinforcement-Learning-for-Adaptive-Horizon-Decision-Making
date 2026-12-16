"""Paper Eqs. (10)-(20), with time on axis 0 and scale on axis -1."""
import jax.numpy as jnp


def finite_targets(values, rewards, discounts, horizon, continuation=None):
    count = rewards.shape[0]
    horizon = min(int(horizon), count)
    if horizon < 1 or values.shape[0] != count + 1:
        raise ValueError('Expected H>=1 and T+1 value states for T rewards')
    gammas = jnp.asarray(discounts, dtype=values.dtype)
    returns = jnp.zeros_like(values[:-1])
    alive = jnp.ones_like(rewards)
    continuation = jnp.ones_like(rewards) if continuation is None else continuation
    for j in range(horizon):
        valid = count - j
        returns = returns.at[:valid].add(alive[:valid, ..., None] * rewards[j:, ..., None] * gammas**j)
        alive = alive.at[:valid].multiply(continuation[j:])
    steps = jnp.arange(count)
    lengths = jnp.minimum(count - steps, horizon)
    tails = values[steps + lengths]
    powers = gammas**lengths.reshape((count,) + (1,) * (values.ndim - 2) + (1,))
    return returns + alive[..., None] * powers * tails


def consistency_error(values, targets):
    delta = values[..., 1:] - values[..., :-1]
    target_delta = targets[..., 1:] - targets[..., :-1]
    return jnp.concatenate((jnp.zeros_like(values[..., :1]), jnp.square(delta - target_delta)), axis=-1)


def dual_gate(error, attention):
    combined = jnp.minimum(1.0 / (1.0 + error), attention)
    parts = [jnp.ones_like(combined[..., 0])]
    for k in range(1, combined.shape[-1]):
        parts.append(jnp.minimum(parts[-1], combined[..., k]))
    return jnp.stack(parts, axis=-1)


def fuse(values, alphas):
    residuals = jnp.concatenate((values[..., :1], values[..., 1:] - values[..., :-1]), axis=-1)
    return (alphas * residuals).sum(axis=-1)
