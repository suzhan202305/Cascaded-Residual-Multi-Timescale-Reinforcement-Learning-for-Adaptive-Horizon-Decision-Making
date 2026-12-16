"""Historical four-layer visual encoder for the maintained SAC."""
import flax.linen as nn
import jax.numpy as jnp
import numpy as np

class PixelEncoder(nn.Module):
    @nn.compact
    def __call__(self, observations):
        single = observations.ndim == 3
        x = observations[None] if single else observations
        x = jnp.transpose(x.astype(jnp.float32) / 255.0 - 0.5, (0, 2, 3, 1))
        for i, stride in enumerate((2, 1, 1, 1)):
            x = nn.Conv(32, (3, 3), strides=(stride, stride), padding='VALID',
                kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)),
                bias_init=nn.initializers.zeros, name=f'conv{i}')(x)
            x = nn.relu(x)
        x = jnp.transpose(x, (0, 3, 1, 2)).reshape((x.shape[0], -1))
        return x[0] if single else x

class PixelTrunk(nn.Module):
    """Historical visual SAC/DrQ feature projection."""
    feature_dim: int = 50

    @nn.compact
    def __call__(self, representation):
        features = nn.Dense(self.feature_dim,
            kernel_init=nn.initializers.orthogonal(2.0 ** 0.5),
            name='projection')(representation)
        features = nn.LayerNorm(epsilon=1e-5, name='norm')(features)
        return nn.tanh(features)
