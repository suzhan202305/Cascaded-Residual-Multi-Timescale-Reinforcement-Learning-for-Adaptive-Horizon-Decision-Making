"""State-query cross-attention for the paper's semantic horizon track."""
import flax.linen as nn
import jax.numpy as jnp


class HorizonAttention(nn.Module):
    dim: int = 128

    @nn.compact
    def __call__(self, states, features, values, discounts):
        if features.shape[:-1] != values.shape:
            raise ValueError("Attention requires one critic feature vector per scale")
        gamma = jnp.broadcast_to(discounts, values.shape)[..., None]
        tokens = jnp.concatenate((features, values[..., None], gamma), axis=-1)
        query = nn.Dense(self.dim, name='query')(states)
        keys = nn.Dense(self.dim, name='key')(tokens)
        vals = nn.Dense(self.dim, name='value')(tokens)
        scores = (query[..., None, :] * keys).sum(-1) / jnp.sqrt(self.dim)
        weights = nn.softmax(scores, axis=-1)
        context = (weights[..., None] * vals).sum(-2)
        context = jnp.broadcast_to(context[..., None, :], keys.shape)
        hidden = nn.tanh(nn.Dense(self.dim, name='out_hidden')(jnp.concatenate((context, keys), axis=-1)))
        return nn.sigmoid(nn.Dense(1, name='out')(hidden)[..., 0])
